"""SQL wrapper for AGE's ``cypher()`` table function.

AGE exposes openCypher through::

    SELECT * FROM cypher('<graph>', $tag$<openCypher>$tag$) AS (c agtype, ...)

The graph name and the Cypher text CANNOT be bound as SQL parameters —
``cypher()`` is a parse-time placeholder — so they are inlined with strict
validation and escaping:

* the graph name must be a plain SQL identifier (``validate_graph_name``)
* the Cypher body is embedded verbatim between a per-call hex dollar-quote
  tag that cannot collide with any ``$...$`` sequence in the body
* string values are inlined with ``to_agtype_literal`` (JSON quoting)
"""

import hashlib
import re

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def validate_graph_name(name: str) -> str:
    """Return ``name`` if it is a safe SQL identifier, else raise ValueError.

    The graph name is inlined into the SQL text, so anything beyond a plain
    identifier is rejected outright (no quoting, no escaping — no way).
    """
    if not isinstance(name, str) or not _IDENTIFIER_RE.match(name):
        raise ValueError(
            f"Unsafe AGE graph name {name!r}: expected [A-Za-z_][A-Za-z0-9_]*"
        )
    return name


def sql_quote(value: str) -> str:
    """Single-quote a SQL string literal (embedded quotes doubled)."""
    return "'" + str(value).replace("'", "''") + "'"


def _make_dollar_tag(body: str) -> str:
    """A 16-char hex dollar-quote tag not occurring as ``$tag$`` in body.

    The tag must also be a valid Postgres identifier: dollar-quote tags
    starting with a digit make Postgres parse ``$1…`` as a positional
    parameter. A leading ``f`` keeps the tag pure hex (test contract) and
    identifier-valid.
    """
    seed = body
    while True:
        tag = "f" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:15]
        if f"${tag}$" not in body:
            return tag
        seed += "~"


def make_cypher_sql(graph_name: str, cypher_text: str, columns: list[str]) -> str:
    """Build the full ``SELECT * FROM cypher(...)`` statement.

    ``columns`` are the RETURN aliases — each becomes an ``agtype`` output
    column; an empty list yields ``AS ()``.
    """
    safe_graph = validate_graph_name(graph_name)
    tag = _make_dollar_tag(cypher_text)
    column_defs = ", ".join(f"{column} agtype" for column in columns)
    return (
        f"SELECT * FROM cypher({sql_quote(safe_graph)}, ${tag}$"
        f"{cypher_text}${tag}$) AS ({column_defs})"
    )
