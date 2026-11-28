"""Pure operations layer for the AGE adapter (M3).

Node/edge normalization, Cypher statement builders and Cypher text
utilities. Everything here is side-effect free and unit-tested offline
(``tests/unit/test_operations.py``); the adapter methods combine these
with the pool and the live suite (``tests/test_age.py``).

AGE 1.8 constraints these builders respect (verified live):

* one statement per ``cypher()`` call — no ``;``-joined multi-clauses
* Cypher map literals accept BARE-identifier keys only (no quoted keys)
  — values are inlined via ``cypher_value_literal`` (JSON-style
    strings; bare-identifier nested maps — the only form AGE 1.8
    Cypher accepts)
* string values use JSON (double) quoting, which AGE's Cypher accepts
"""

import base64
import datetime
import decimal
import json
import math
import re
import uuid
from typing import Any

from .agtype import to_agtype_literal

# A property key that is a plain Cypher identifier. Anything else needs
# the SQL upsert path (IMPL.md D8) because AGE 1.8 map literals reject
# quoted keys.
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PARAM_RE = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")


# ----------------------------------------------------------------------
# Normalization
# ----------------------------------------------------------------------


def _sanitize(value: Any) -> Any:
    """Make a property value JSON-serializable for agtype inlining."""
    if isinstance(value, dict):
        return {str(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    if isinstance(value, (set, frozenset)):
        try:
            return sorted(_sanitize(v) for v in value)
        except TypeError:
            return [_sanitize(v) for v in value]
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    if isinstance(value, decimal.Decimal):
        return float(value)
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    return value


def normalize_node(node: Any) -> tuple[str, dict]:
    """Normalize a node (DataPoint | dict | str) to ``(id, props)``.

    ``props`` always carries the string ``id`` under ``"id"`` and is
    JSON-serializable. Mirrors the neo4j adapter's normalization
    (``model_dump()`` with a ``dict()`` fallback, id as ``str``).
    """
    if isinstance(node, str):
        return node, {"id": node}
    if isinstance(node, tuple):
        # GraphDBInterface's Node alias: (node_id, properties)
        node_id, props = node
        if node_id in (None, ""):
            raise ValueError(f"Node is missing an 'id': {node!r}")
        raw: dict = dict(props)
        raw["id"] = str(node_id)
        return str(node_id), _sanitize(raw)
    if hasattr(node, "model_dump"):
        raw: dict = dict(node.model_dump())
    elif isinstance(node, dict):
        raw = dict(node)
    else:
        raise TypeError(f"Unsupported node type: {type(node).__name__}")
    if raw.get("id") in (None, ""):
        raise ValueError(f"Node is missing an 'id': {node!r}")
    node_id = str(raw["id"])
    props = _sanitize(raw)
    props["id"] = node_id
    return node_id, props


# Learned-value property written by improve() on edges. An upsert
# carrying a fresh default (None) must not erase a stored value.
_LEARNED_EDGE_PROPS = ("feedback_weight",)

_EDGE_KEY_NAMES = (
    "source_node_id",
    "source",
    "target_node_id",
    "target",
    "type",
    "relationship_name",
    "relationship_type",
)


def normalize_edge(edge: Any) -> tuple[str, str, str, dict]:
    """Normalize an edge to ``(source_id, target_id, rel, props)``.

    Accepts the contract 4-tuple and a dict with
    ``source_node_id``/``target_node_id`` plus ``type`` (or a
    ``relationship_name``/``relationship_type`` alias); any other dict
    keys become edge properties.
    """
    if isinstance(edge, dict):
        source = edge.get("source_node_id", edge.get("source"))
        target = edge.get("target_node_id", edge.get("target"))
        rel = edge.get("type") or edge.get("relationship_name") or edge.get(
            "relationship_type"
        )
        props = {k: v for k, v in edge.items() if k not in _EDGE_KEY_NAMES}
    elif isinstance(edge, (tuple, list)):
        if len(edge) != 4:
            raise ValueError(
                f"Edge tuple must have 4 items (source, target, rel, props): {edge!r}"
            )
        source, target, rel, props = edge
        props = props or {}
    else:
        raise TypeError(f"Unsupported edge type: {type(edge).__name__}")
    if source in (None, "") or target in (None, "") or rel in (None, ""):
        raise ValueError(f"Edge requires source, target and relationship: {edge!r}")
    return str(source), str(target), str(rel), _sanitize(dict(props))


# ----------------------------------------------------------------------
# Cypher text utilities
# ----------------------------------------------------------------------


def _string_mask(text: str) -> list[bool]:
    """Per-character mask: True where the char is inside a string literal.

    Tracks single- and double-quoted strings with ``\\`` escapes.
    """
    mask = [False] * len(text)
    in_string = None
    i = 0
    while i < len(text):
        ch = text[i]
        if in_string:
            mask[i] = True
            if ch == "\\" and i + 1 < len(text):
                mask[i + 1] = True
                i += 2
                continue
            if ch == in_string:
                in_string = None
        elif ch in ("'", '"'):
            in_string = ch
            mask[i] = True
        i += 1
    return mask


def parse_cypher_return_aliases(query: str) -> list[str]:
    """Return the output-column names for a Cypher RETURN projection.

    AGE fills ``cypher() ... AS (c agtype)`` columns positionally, so the
    names are ours to choose: an explicit ``AS alias`` wins, a bare
    identifier becomes its own name, anything else gets ``r1``/``r2``/….
    The LAST top-level RETURN (string-literal aware) is the projection.
    """
    mask = _string_mask(query)
    last_return = -1
    for m in re.finditer(r"\bRETURN\b", query, re.IGNORECASE):
        if not mask[m.start()]:
            last_return = m.end()
    if last_return == -1:
        raise ValueError(f"No RETURN clause in Cypher query: {query[:200]!r}")

    body = query[last_return:].strip()
    if body.endswith(";"):
        body = body[:-1].rstrip()
    if not body:
        raise ValueError(f"Empty RETURN projection: {query[:200]!r}")

    # top-level comma split (string + bracket aware); mask recomputed on
    # the (stripped) body so indices line up
    body_mask = _string_mask(body)
    items: list[str] = []
    depth = 0
    current: list[str] = []
    for i, ch in enumerate(body):
        if body_mask[i]:
            current.append(ch)
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            items.append("".join(current).strip())
            current = []
            continue
        current.append(ch)
    items.append("".join(current).strip())

    aliases: list[str] = []
    for position, item in enumerate(items, start=1):
        if not item:
            raise ValueError(f"Malformed RETURN projection: {query[:200]!r}")
        m = re.search(r"\bAS\s+([A-Za-z_][A-Za-z0-9_]*)\s*$", item, re.IGNORECASE)
        if m:
            aliases.append(m.group(1))
        elif re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", item):
            aliases.append(item)
        else:
            # position-based so the name is stable per output column
            aliases.append(f"r{position}")
    return aliases


def inline_cypher_params(query: str, params: dict) -> str:
    """Replace ``$name`` Cypher parameters with inlined agtype literals.

    ``cypher()`` only binds parameters for prepared statements, so values
    are inlined (D8). String literals in the query are protected; a
    ``$name`` without a matching param raises (never silently kept).
    """
    mask = _string_mask(query)
    out: list[str] = []
    i = 0
    n = len(query)
    while i < n:
        if mask[i]:
            out.append(query[i])
            i += 1
            continue
        if query[i] == "$" and i > 0 and query[i - 1] == "$":
            # dollar-quote start ($$) — leave untouched
            out.append(query[i])
            i += 1
            continue
        m = _PARAM_RE.match(query, i)
        if m and not mask[i]:
            name = m.group(1)
            if name not in params:
                raise ValueError(f"Unbound Cypher parameter: ${name}")
            out.append(cypher_value_literal(params[name]))
            i = m.end()
            continue
        out.append(query[i])
        i += 1
    return "".join(out)


# ----------------------------------------------------------------------
# Identifier checks + D8 write-path split
# ----------------------------------------------------------------------


def is_identifier(key: str) -> bool:
    """True if the key is a bare Cypher identifier (usable in map
    literals / SET)."""
    return bool(_IDENTIFIER_RE.match(key))


def cypher_value_literal(value: Any) -> str:
    """Render one property value for inlining into a Cypher expression
    (map-literal value, SET right-hand side, ``$param`` substitution).

    AGE 1.8 accepts both single- and double-quoted strings in Cypher,
    but only double-quoted strings with JSON escapes round-trip through
    agtype storage back to the JSON-superset parser, so strings are
    always rendered JSON-style. Dict values are rendered as Cypher map
    literals with **bare-identifier keys** — the only form AGE accepts
    (quoted keys are a syntax error at any nesting depth); a dict with
    a non-identifier key raises ``ValueError`` so the caller can fall
    back to the SQL ``::agtype`` path.

    Raises ``ValueError`` for non-finite floats and non-identifier map
    keys.
    """
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, decimal.Decimal):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float not inlineable: {value!r}")
        return json.dumps(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(cypher_value_literal(v) for v in value) + "]"
    if isinstance(value, dict):
        for k in value:
            if not _IDENTIFIER_RE.match(str(k)):
                raise ValueError(
                    f"map key {k!r} is not a bare Cypher identifier; "
                    "use the SQL upsert path"
                )
        return (
            "{"
            + ",".join(
                f"{k}:{cypher_value_literal(v)}" for k, v in value.items()
            )
            + "}"
        )
    raise ValueError(f"unrepresentable Cypher literal type: {type(value).__name__}")


def needs_sql_path(props: dict) -> bool:
    """True if the property map cannot be inlined as a Cypher map
    literal (D8): any dict key at any nesting depth that is not a bare
    Cypher identifier, or a non-finite float. Such values go through
    the SQL ``::agtype`` upsert path instead.

    (AGE 1.8 Cypher map literals accept bare-identifier keys only —
    nested map values included — while the JSON ``::agtype`` cast
    accepts quoted keys anywhere.)
    """

    def check(value) -> bool:
        if isinstance(value, dict):
            return any(
                not _IDENTIFIER_RE.match(str(k)) or check(v)
                for k, v in value.items()
            )
        if isinstance(value, (list, tuple, set, frozenset)):
            return any(check(v) for v in value)
        if isinstance(value, float):
            return not math.isfinite(value)
        return False

    return check(props)


# ----------------------------------------------------------------------
# Statement builders (one statement per cypher() call — AGE 1.8)
# ----------------------------------------------------------------------


def _props_map(props: dict) -> str:
    """A Cypher map literal with bare-identifier keys.

    Values are rendered by :func:`cypher_value_literal` so nested maps
    use bare-identifier keys (the only form AGE 1.8 accepts); a value
    that cannot be inlined raises ``ValueError``.
    """
    parts = []
    for key, value in props.items():
        if not _IDENTIFIER_RE.match(str(key)):
            raise ValueError(
                f"Property key {key!r} is not a bare Cypher identifier; "
                "non-identifier keys require the SQL upsert path (D8)"
            )
        parts.append(f"{key}: {cypher_value_literal(value)}")
    return "{" + ", ".join(parts) + "}"


def node_create_cypher(nodes: list[tuple[str, dict]]) -> str:
    """``CREATE (n0:Entity {…}), (n1:Entity {…})`` — one statement."""
    if not nodes:
        raise ValueError("node_create_cypher requires at least one node")
    creates = [
        f"(n{i}:Entity {_props_map(props)})" for i, (_node_id, props) in enumerate(nodes)
    ]
    return "CREATE " + ", ".join(creates)


def node_update_cypher(node_id: str, props: dict) -> str:
    """``MATCH (n:Entity {id}) SET n.k = v, …`` — one node, one statement."""
    match = f"MATCH (n:Entity {{id: {to_agtype_literal(node_id)}}})"
    if not props:
        return match
    sets = []
    for key, value in props.items():
        if not _IDENTIFIER_RE.match(str(key)):
            raise ValueError(
                f"Property key {key!r} is not a bare Cypher identifier; "
                "non-identifier keys require the SQL upsert path (D8)"
            )
        sets.append(f"n.{key} = {cypher_value_literal(value)}")
    return f"{match} SET " + ", ".join(sets)


def nodes_existing_cypher(node_ids: list[str]) -> str:
    """Phase 1 of the two-phase upsert: read back the existing nodes."""
    ids = ",".join(to_agtype_literal(i) for i in node_ids)
    return f"MATCH (n:Entity) WHERE n.id IN [{ids}] RETURN n"


def nodes_delete_cypher(node_ids: list[str]) -> str:
    ids = ",".join(to_agtype_literal(i) for i in node_ids)
    return f"MATCH (n:Entity) WHERE n.id IN [{ids}] DETACH DELETE n"


def edge_upsert_cypher(
    source_id: str, target_id: str, rel: str, props: dict
) -> str:
    """``MATCH (a), (b) MERGE (a)-[e:EDGE {s,t,r}]->(b) [SET e.k = v]``.

    Edges whose endpoints do not exist are skipped by the MATCH (the
    contract behavior). The (s, t, r) triple is the edge identity.
    """
    text = (
        f"MATCH (a:Entity {{id: {to_agtype_literal(source_id)}}}), "
        f"(b:Entity {{id: {to_agtype_literal(target_id)}}}) "
        f"MERGE (a)-[e:EDGE {{s: {to_agtype_literal(source_id)}, "
        f"t: {to_agtype_literal(target_id)}, r: {to_agtype_literal(rel)}}}]->(b)"
    )
    if props:
        sets = []
        for key, value in props.items():
            if not _IDENTIFIER_RE.match(str(key)):
                raise ValueError(
                    f"Edge property key {key!r} is not a bare Cypher identifier; "
                    "non-identifier keys require the SQL upsert path (D8)"
                )
            # Learned state (improve()): an incoming field default (None)
            # must not erase a stored value on the edge.
            if key in _LEARNED_EDGE_PROPS and value is None:
                continue
            sets.append(f"e.{key} = {cypher_value_literal(value)}")
        if sets:
            text += " SET " + ", ".join(sets)
    return text


def get_node_cypher(node_id: str) -> str:
    return f"MATCH (n:Entity {{id: {to_agtype_literal(node_id)}}}) RETURN n"


def get_nodes_cypher(node_ids: list[str]) -> str:
    ids = ",".join(to_agtype_literal(i) for i in node_ids)
    return f"MATCH (n:Entity) WHERE n.id IN [{ids}] RETURN n"


def get_edges_cypher(node_id: str) -> str:
    return (
        f"MATCH (n:Entity {{id: {to_agtype_literal(node_id)}}})"
        "-[e:EDGE]-(m:Entity) RETURN e"
    )


def get_neighbors_cypher(node_id: str) -> str:
    return (
        f"MATCH (n:Entity {{id: {to_agtype_literal(node_id)}}})"
        "-[e:EDGE]-(m:Entity) RETURN m"
    )


def get_connections_cypher(node_id: str) -> str:
    return (
        f"MATCH (n:Entity {{id: {to_agtype_literal(node_id)}}})"
        "-[e:EDGE]-(m:Entity) RETURN n, e, m"
    )


def graph_nodes_cypher() -> str:
    return "MATCH (n:Entity) RETURN n"


def graph_edges_cypher() -> str:
    return "MATCH (a:Entity)-[e:EDGE]->(b:Entity) RETURN e"


def count_nodes_cypher() -> str:
    return "MATCH (n:Entity) RETURN count(n) AS c"


def count_edges_cypher() -> str:
    return "MATCH ()-[e:EDGE]->() RETURN count(e) AS c"


def has_edge_cypher(source_id: str, target_id: str, rel: str) -> str:
    """Directional edge existence for one (s, t, r) triple."""
    return (
        f"MATCH (a:Entity {{id: {to_agtype_literal(source_id)}}})"
        f"-[e:EDGE]->(b:Entity {{id: {to_agtype_literal(target_id)}}}) "
        f"WHERE e.r = {to_agtype_literal(rel)} RETURN count(e) AS c"
    )


def has_edges_cypher(source_ids: list[str], target_ids: list[str]) -> str:
    """All edges inside a source/target id box (the Python filter keeps
    the exact triples)."""
    s = ",".join(to_agtype_literal(i) for i in source_ids)
    t = ",".join(to_agtype_literal(i) for i in target_ids)
    return (
        f"MATCH (a:Entity)-[e:EDGE]->(b:Entity) "
        f"WHERE a.id IN [{s}] AND b.id IN [{t}] "
        "RETURN a.id AS s, b.id AS t, e.r AS r"
    )


def delete_all_cypher() -> str:
    """Clear every vertex (DETACH removes incident edges).

    The adapter's ``delete_graph()`` clears the graph's CONTENT — the
    namespace itself is dropped only by the dataset handler.
    """
    return "MATCH (n:Entity) DETACH DELETE n"
