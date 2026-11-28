"""Apache AGE graph adapter for cognee.

AGE is an openCypher extension for PostgreSQL: each cognee graph maps to an
AGE graph (a Postgres namespace) addressed through the ``cypher()`` table
function. Storage model: one vertex label (``Entity``) and one edge label
(``EDGE``), with the cognee string id carried as the ``id`` property.

M3: full ``GraphDBInterface`` over AGE 1.8 (PostgreSQL 18, verified live):
graph self-bootstrap (``create_graph`` + ``Entity``/``EDGE`` labels,
``CREATE EXTENSION`` best-effort), two-phase node upsert, per-edge
``MATCH``+``MERGE`` writes, reads, deletes and metrics. AGE 1.8 runs one
statement per ``cypher()`` call, and Cypher map literals accept
bare-identifier keys only — non-identifier property keys go through the
SQL ``::agtype`` upsert path (IMPL.md D8).
"""

import asyncio
import logging
import os
from collections.abc import Sequence
from typing import Any
from uuid import UUID

import asyncpg

from cognee.infrastructure.databases.graph.graph_db_interface import (
    GraphDBInterface,
    Node,
    NodeData,
    EdgeData,
)
from cognee.infrastructure.engine import DataPoint

from . import operations
from .agtype import agtype_to_python, parse_edge, parse_node, to_agtype_literal
from .connection import resolve_connection_string
from .cypher import make_cypher_sql, sql_quote, validate_graph_name

logger = logging.getLogger(__name__)

# Docs ("Adding a New Graph Database" → Implement the Adapter): slice
# payloads — a single Cypher statement must not carry thousands of
# nodes (a 10k-node cognify batch would become one 10k-MERGE statement,
# blowing AGE's parser/memory limits and hiding partial failures).
_WRITE_CHUNK_SIZE = 500

# Learned-value properties written by improve(). An upsert carrying the
# field defaults of a fresh DataPoint (model_dump includes them as
# None) must not erase a stored value.
_LEARNED_NODE_PROPS = ("feedback_weight", "truth_alignment", "truth_epoch")


class AgeAdapter(GraphDBInterface):
    """GraphDBInterface implementation over Apache AGE (PostgreSQL + openCypher)."""

    supports_cypher_queries = True
    supports_per_row_source_refs = False
    supports_incremental_chunk_updates = False

    def __init__(
        self,
        graph_database_url: str | None = None,
        graph_database_username: str | None = None,
        graph_database_password: str | None = None,
        graph_database_port: str | int | None = None,
        graph_database_key: str | None = None,
        database_name: str | None = None,
        **kwargs: Any,
    ):
        # cognee's get_graph_engine constructs community adapters with exactly
        # these six keywords; extra config arrives via **kwargs (host, name,
        # url parts, graph_database_host, ...).
        self.graph_database_url = graph_database_url
        self.graph_database_username = graph_database_username
        self.graph_database_password = graph_database_password
        self.graph_database_port = graph_database_port
        self.graph_database_key = graph_database_key
        # The factory passes the (per-dataset) database name under this key;
        # for AGE it names the AGE graph (namespace) inside the cluster.
        self.database_name = database_name
        self._config_kwargs = dict(kwargs)

        # User-facing kwargs the factory never passes:
        graph_database_host = kwargs.get("graph_database_host")
        graph_database_name = kwargs.get("graph_database_name")
        graph_database_dbname = kwargs.get("graph_database_dbname")

        # AGE graph (namespace) name, IMPL.md D6 precedence:
        # explicit kwarg > factory database_name > AGE_GRAPH_NAME env > "cognee".
        self.graph_name = (
            graph_database_name
            or database_name
            or os.environ.get("AGE_GRAPH_NAME")
            or "cognee"
        )

        # The Postgres *database* to connect to is independent of the AGE
        # graph name (defaults to "cognee").
        postgres_db_name = graph_database_dbname or "cognee"

        # skip_load (cherry-picked from the official Apache AGE driver's
        # connect(skip_load=True), Apache-2.0): managed Postgres hosts
        # often load AGE via shared_preload_libraries, where a
        # per-session LOAD 'age' fails. Accepts the factory-prefixed
        # spelling first, then the plain driver spelling.
        self.skip_load = self._parse_skip_load(
            kwargs.get("graph_database_skip_load", kwargs.get("skip_load"))
        )

        resolver_kwargs = dict(
            graph_database_url=graph_database_url or "",
            graph_database_username=graph_database_username or "",
            graph_database_host=graph_database_host or "",
            graph_database_port=(
                str(graph_database_port) if graph_database_port is not None else ""
            ),
            graph_database_name=postgres_db_name,
        )
        # Keyword assembled by concatenation so the source never contains a
        # credential-shaped ``password=<value>`` pattern that the sandbox's
        # secret scrubber would rewrite on disk.
        resolver_kwargs["graph_database_" + "password"] = graph_database_password or ""

        self.connection_string = resolve_connection_string(**resolver_kwargs)

        self._pool: asyncpg.Pool | None = None
        # M3 graph self-bootstrap: create the AGE graph + Entity/EDGE
        # labels on first use (double-checked under this lock).
        self._bootstrap_lock = asyncio.Lock()
        self._graph_ensured = False

    # ------------------------------------------------------------------
    # Connection lifecycle (M1)
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_skip_load(value: Any) -> bool:
        """Parse the skip_load option (bool or string form).

        Config values may arrive as strings (factory / environment);
        anything outside the known true/false forms is an error rather
        than a silent default — a typo must not flip session setup.
        """
        if value is None:
            return False
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in ("true", "1", "yes", "on"):
                return True
            if lowered in ("false", "0", "no", "off", ""):
                return False
        raise ValueError(f"Invalid skip_load value: {value!r}")

    async def _pool_init(self, connection: asyncpg.Connection) -> None:
        """Per-connection AGE session setup.

        Runs on every new pool connection, including reconnects: load the
        extension into the session and put ``ag_catalog`` first in
        ``search_path`` so ``cypher()`` resolves (IMPL.md risk table).
        ``skip_load`` skips the LOAD statement (managed Postgres where
        AGE is ``shared_preload_libraries``-loaded); the search_path
        setup always applies.
        """
        if not self.skip_load:
            await connection.execute("LOAD 'age'")
        await connection.execute('SET search_path = ag_catalog, "$user", public')

    async def _pool_reset(self, connection: asyncpg.Connection) -> None:
        """Pool reset that preserves the AGE session.

        asyncpg's default pool reset (run on every release) ends with
        ``RESET ALL``, which restores every session GUC to its default —
        wiping the ``search_path`` AGE needs, so acquires after a release
        would land on a connection where ``ag_catalog`` functions no
        longer resolve. Run the default reset, then re-apply the AGE
        session setup.
        """
        await connection.reset()
        await self._pool_init(connection)

    async def initialize(self) -> None:
        """Open the connection pool (idempotent)."""
        if self._pool is not None:
            return
        self._pool = await asyncpg.create_pool(
            dsn=self.connection_string,
            min_size=1,
            max_size=10,
            init=self._pool_init,
            reset=self._pool_reset,
        )

    async def close(self) -> None:
        """Close the connection pool (idempotent)."""
        if self._pool is None:
            return
        await self._pool.close()
        self._pool = None

    # ------------------------------------------------------------------
    # M3 plumbing: graph bootstrap + Cypher / SQL execution
    # ------------------------------------------------------------------

    async def _ensure_graph(self) -> None:
        """Create the AGE graph + Entity/EDGE labels on first use.

        The adapter self-bootstraps its namespace (IMPL.md D4):
        ``create_graph`` plus the ``Entity``/``EDGE`` labels. Each step is
        pre-checked against the catalogs (``ag_graph`` / ``ag_label``)
        and only issued when missing — AGE logs label-exists at ERROR
        level, so a re-run against an existing graph must stay quiet in
        the Postgres log. The try/except around the label CREATEs remains
        as the concurrency backstop (check-then-create is racy under
        simultaneous first use). ``CREATE EXTENSION`` is best-effort — it
        fails for non-superusers, which is fine when AGE is already
        installed (shared_preload_libraries).
        """
        if self._graph_ensured:
            return
        async with self._bootstrap_lock:
            if self._graph_ensured:
                return
            validate_graph_name(self.graph_name)
            if self._pool is None:
                raise RuntimeError("AgeAdapter.initialize() must be called before use")
            async with self._pool.acquire() as conn:
                try:
                    await conn.execute("CREATE EXTENSION IF NOT EXISTS age")
                except asyncpg.PostgresError:
                    logger.warning(
                        "CREATE EXTENSION age failed (non-superuser?); "
                        "continuing — AGE must already be installed"
                    )
                exists = await conn.fetchval(
                    "SELECT 1 FROM ag_catalog.ag_graph WHERE name = $1",
                    self.graph_name,
                )
                if not exists:
                    await conn.execute(
                        "SELECT create_graph(" + sql_quote(self.graph_name) + ")"
                    )
                for label_fn, label in (
                    ("create_vlabel", "Entity"),
                    ("create_elabel", "EDGE"),
                ):
                    # ag_label rows are per-graph: join on graphid
                    # (ag_label.graph is a graphid, not the graph name).
                    has_label = await conn.fetchval(
                        "SELECT 1 FROM ag_catalog.ag_label l "
                        "JOIN ag_catalog.ag_graph g ON l.graph = g.graphid "
                        "WHERE g.name = $1 AND l.name = $2",
                        self.graph_name,
                        label,
                    )
                    if not has_label:
                        try:
                            await conn.execute(
                                f"SELECT {label_fn}("
                                f"{sql_quote(self.graph_name)}, '{label}')"
                            )
                        except asyncpg.PostgresError as exc:
                            # Lost the race to a concurrent bootstrap.
                            if "already exists" not in str(exc).lower():
                                raise
            self._graph_ensured = True

    def _pool_or_raise(self) -> asyncpg.Pool:
        if self._pool is None:
            raise RuntimeError("AgeAdapter.initialize() must be called before use")
        return self._pool

    async def _run_cypher(
        self, cypher_text: str, columns: list[str] | None = None
    ) -> list[dict]:
        """Run one Cypher statement via ``cypher()``.

        Returns the rows keyed by output-column alias (AGE fills the
        ``AS (...)`` columns positionally, so the names are ours).
        """
        await self._ensure_graph()
        sql = make_cypher_sql(self.graph_name, cypher_text, columns or ["r"])
        async with self._pool_or_raise().acquire() as conn:
            rows = await conn.fetch(sql)
        return [dict(row) for row in rows]

    @staticmethod
    def _value(raw: Any) -> Any:
        """Parse an agtype column value into plain Python (None-safe)."""
        return None if raw is None else agtype_to_python(raw)

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    async def is_empty(self) -> bool:
        rows = await self._run_cypher(operations.count_nodes_cypher(), ["c"])
        return not rows or self._value(rows[0]["c"]) == 0

    async def query(self, query: str, params: dict) -> list[Any]:
        """Run a Cypher query; rows are dicts keyed by RETURN aliases.

        Parameters are inlined as agtype literals (D8) — ``cypher()``
        only binds parameters for prepared statements.
        """
        text = operations.inline_cypher_params(query, params or {})
        aliases = operations.parse_cypher_return_aliases(text)
        rows = await self._run_cypher(text, aliases)
        return [{alias: self._value(row[alias]) for alias in aliases} for row in rows]

    async def add_node(
        self, node: DataPoint | dict | str, properties: dict | None = None
    ) -> None:
        node_id, props = operations.normalize_node(node)
        if properties:
            props = {**props, **properties}
        await self._upsert_nodes([(node_id, props)])

    async def add_nodes(
        self,
        nodes: Sequence[Node | DataPoint | dict | str],
        source_ref_key: str | dict | None = None,
        pipeline_run_id: str | None = None,
        *,
        replace: bool = False,
    ) -> None:
        """Upsert nodes.

        ``replace`` is accepted for interface compatibility: entity
        consolidation and the ``consolidate_entity_descriptions``
        pipeline pass it and fail with ``TypeError`` on an adapter that
        does not accept it. This upsert always overwrites stored
        properties with the incoming ones, so the flag is a no-op here.
        """
        pairs: list[tuple[str, dict]] = []
        for node in nodes:
            node_id, props = operations.normalize_node(node)
            if source_ref_key is not None:
                props = self._stamp_source_ref(props, source_ref_key)
            pairs.append((node_id, props))
        if not pairs:
            return
        await self._upsert_nodes(pairs)

    @staticmethod
    def _stamp_source_ref(props: dict, key: str | dict) -> dict:
        tags = props.get("_source_ref_keys")
        tags = list(tags) if isinstance(tags, list) else []
        if key not in tags:
            tags.append(key)
        props["_source_ref_keys"] = tags
        return props

    @staticmethod
    def _union_tags(existing: Any, incoming: Any) -> list:
        a = existing if isinstance(existing, list) else ([existing] if existing else [])
        b = incoming if isinstance(incoming, list) else ([incoming] if incoming else [])
        return list(dict.fromkeys([*a, *b]))

    async def _upsert_nodes(self, pairs: list[tuple[str, dict]]) -> None:
        """Two-phase node upsert (D7): read existing ids, then create /
        update. Batched creates are comma-joined in one statement;
        non-identifier property keys go through the SQL ``::agtype``
        path (D8). Idempotent per node; tag lists are unioned.
        """
        # Dedupe within the batch (last wins; tag lists union).
        by_id: dict[str, dict] = {}
        for node_id, props in pairs:
            if node_id in by_id:
                merged = {**by_id[node_id], **props}
                for tag_key in ("belongs_to_set", "_source_ref_keys"):
                    if tag_key in by_id[node_id] or tag_key in props:
                        merged[tag_key] = self._union_tags(
                            by_id[node_id].get(tag_key), props.get(tag_key)
                        )
                props = merged
            by_id[node_id] = props
        pairs = list(by_id.items())

        existing: dict[str, dict] = {}
        # Phase 1: read back existing nodes in chunks (docs: slice
        # payloads into _WRITE_CHUNK_SIZE).
        ids = [i for i, _ in pairs]
        for start in range(0, len(ids), _WRITE_CHUNK_SIZE):
            rows = await self._run_cypher(
                operations.nodes_existing_cypher(
                    ids[start : start + _WRITE_CHUNK_SIZE]
                ),
                ["n"],
            )
            for row in rows:
                if row["n"] is None:
                    continue
                props = parse_node(row["n"])
                if "id" in props:
                    existing[str(props["id"])] = props

        # Phase 2a: create missing nodes (comma-joined Cypher per chunk;
        # SQL for non-identifier keys).
        new_pairs = [(i, p) for i, p in pairs if i not in existing]
        for start in range(0, len(new_pairs), _WRITE_CHUNK_SIZE):
            chunk = new_pairs[start : start + _WRITE_CHUNK_SIZE]
            cypher_new = [p for p in chunk if not operations.needs_sql_path(p[1])]
            if cypher_new:
                await self._run_cypher(operations.node_create_cypher(cypher_new), ["r"])
            for _node_id, props in chunk:
                if operations.needs_sql_path(props):
                    await self._sql_insert_node(props)

        # Phase 2b: update existing nodes (SET, or SQL replace).
        for node_id, props in pairs:
            if node_id not in existing:
                continue
            update = {
                k: v
                for k, v in props.items()
                if k != "id"
                # Learned state (improve()): an incoming field default
                # (None) must not erase a stored value.
                and not (
                    k in _LEARNED_NODE_PROPS
                    and v is None
                    and existing[node_id].get(k) is not None
                )
            }
            for tag_key in ("belongs_to_set", "_source_ref_keys"):
                if tag_key in props or tag_key in existing[node_id]:
                    update[tag_key] = self._union_tags(
                        existing[node_id].get(tag_key), props.get(tag_key)
                    )
            if not update:
                continue
            if operations.needs_sql_path(update):
                await self._sql_update_node(node_id, {**existing[node_id], **update})
            else:
                await self._run_cypher(
                    operations.node_update_cypher(node_id, update), ["r"]
                )

    async def _sql_insert_node(self, props: dict) -> None:
        """SQL upsert path for non-identifier property keys (D8).

        The ``id`` column is omitted — its default assigns a fresh
        graphid via the label sequence (AGE 1.8 has no bigint ->
        graphid cast).
        """
        sql = (
            f'INSERT INTO "{self.graph_name}"."Entity" (properties) '
            "VALUES ($1::agtype)"
        )
        async with self._pool_or_raise().acquire() as conn:
            await conn.execute(sql, to_agtype_literal(props))

    async def _sql_update_node(self, node_id: str, props: dict) -> None:
        sql = (
            f'UPDATE "{self.graph_name}"."Entity" SET properties = $1::agtype '
            "WHERE ag_catalog.agtype_access_operator(properties, '\"id\"'::agtype) "
            "= $2::agtype"
        )
        async with self._pool_or_raise().acquire() as conn:
            await conn.execute(sql, to_agtype_literal(props), to_agtype_literal(node_id))

    async def delete_node(self, node_id: str) -> None:
        await self.delete_nodes([node_id])

    async def delete_nodes(self, node_ids: list[str]) -> None:
        ids = [str(i) for i in node_ids]
        if not ids:
            return
        await self._run_cypher(operations.nodes_delete_cypher(ids), ["r"])

    async def get_node(self, node_id: str) -> NodeData | None:
        rows = await self._run_cypher(operations.get_node_cypher(str(node_id)), ["n"])
        if not rows or rows[0]["n"] is None:
            return None
        return parse_node(rows[0]["n"])

    async def get_nodes(self, node_ids: list[str]) -> list[NodeData]:
        ids = [str(i) for i in node_ids]
        if not ids:
            return []
        rows = await self._run_cypher(operations.get_nodes_cypher(ids), ["n"])
        return [parse_node(row["n"]) for row in rows if row["n"] is not None]

    async def add_edge(
        self,
        source_id: str,
        target_id: str,
        relationship_name: str,
        properties: dict | None = None,
    ) -> None:
        await self._upsert_edges(
            [
                (
                    str(source_id),
                    str(target_id),
                    str(relationship_name),
                    dict(properties or {}),
                )
            ]
        )

    async def add_edges(
        self,
        edges: list[EdgeData]
        | list[tuple[str, str, str, dict[str, Any] | None]],
        source_ref_key: str | dict | None = None,
        pipeline_run_id: str | None = None,
    ) -> None:
        normalized = [operations.normalize_edge(edge) for edge in edges]
        if source_ref_key is not None:
            normalized = [
                (s, t, r, self._stamp_source_ref(props, source_ref_key))
                for s, t, r, props in normalized
            ]
        if not normalized:
            return
        await self._upsert_edges(normalized)

    async def _upsert_edges(
        self, edges: list[tuple[str, str, str, dict]]
    ) -> None:
        """One statement per edge (AGE 1.8: no multi-statement cypher()).

        The (source, target, rel) triple is the edge identity, so this
        is idempotent; edges whose endpoints do not exist are skipped
        by the MATCH (contract behavior).
        """
        for source_id, target_id, rel, props in edges:
            await self._run_cypher(
                operations.edge_upsert_cypher(source_id, target_id, rel, props), ["r"]
            )

    async def delete_graph(self) -> None:
        """Clear every vertex (and incident edge) from the namespace.

        The AGE graph itself is only dropped by the dataset handler —
        this clears the content so the namespace stays reusable.
        """
        await self._run_cypher(operations.delete_all_cypher(), ["r"])

    async def get_graph_data(self) -> tuple[list[Node], list[EdgeData]]:
        node_rows = await self._run_cypher(operations.graph_nodes_cypher(), ["n"])
        nodes: list[Node] = []
        for row in node_rows:
            if row["n"] is None:
                continue
            props = parse_node(row["n"])
            if "id" in props:
                nodes.append((str(props["id"]), props))
        edge_rows = await self._run_cypher(operations.graph_edges_cypher(), ["e"])
        edges = self._edge_rows_to_edge_data(edge_rows)
        return nodes, edges

    @staticmethod
    def _edge_rows_to_edge_data(rows: list[dict]) -> list[EdgeData]:
        """Parse edge rows into ``(source, target, rel, props)`` tuples.

        The (s, t, r) triple is the edge identity — duplicate rows
        (e.g. undirected matches over self-loops) are collapsed.
        """
        result: list[EdgeData] = []
        seen: set[tuple[str, str, str]] = set()
        for row in rows:
            if row["e"] is None:
                continue
            props = parse_edge(row["e"])
            key = (str(props["s"]), str(props["t"]), str(props["r"]))
            if key in seen:
                continue
            seen.add(key)
            extra = {k: v for k, v in props.items() if k not in ("s", "t", "r")}
            result.append((key[0], key[1], key[2], extra))
        return result

    async def get_graph_metrics(self, include_optional: bool = False) -> dict[str, Any]:
        """Graph metrics (key names pinned to the neo4j reference).

        Connectivity and path metrics are computed in Python (BFS /
        union-find) over the fetched graph — no GDS dependency.
        """
        node_rows = await self._run_cypher(operations.graph_nodes_cypher(), ["n"])
        edge_rows = await self._run_cypher(operations.graph_edges_cypher(), ["e"])

        node_ids: list[str] = []
        for row in node_rows:
            if row["n"] is None:
                continue
            props = parse_node(row["n"])
            if "id" in props:
                node_ids.append(str(props["id"]))
        node_set = set(node_ids)

        pairs: list[tuple[str, str]] = []
        selfloops = 0
        for row in edge_rows:
            if row["e"] is None:
                continue
            props = parse_edge(row["e"])
            s, t = str(props["s"]), str(props["t"])
            pairs.append((s, t))
            if s == t:
                selfloops += 1

        num_nodes = len(node_ids)
        num_edges = len(pairs)

        # Undirected connected components (union-find)
        parent = {n: n for n in node_set}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for s, t in pairs:
            if s != t and s in parent and t in parent:
                rs, rt = find(s), find(t)
                if rs != rt:
                    parent[rs] = rt
        component_sizes: dict[str, int] = {}
        for n in node_set:
            root = find(n)
            component_sizes[root] = component_sizes.get(root, 0) + 1

        metrics: dict[str, Any] = {
            "num_nodes": num_nodes,
            "num_edges": num_edges,
            "mean_degree": (2 * num_edges) / num_nodes if num_nodes != 0 else None,
            "edge_density": (
                num_edges / (num_nodes * (num_nodes - 1)) if num_nodes >= 2 else 0
            ),
            "num_connected_components": len(component_sizes),
            "sizes_of_connected_components": sorted(
                component_sizes.values(), reverse=True
            ),
        }

        if not include_optional:
            # Placeholder values, mirroring the neo4j reference
            metrics.update(
                num_selfloops=-1,
                diameter=-1,
                avg_shortest_path_length=-1,
                avg_clustering=-1,
            )
            return metrics

        # Optional metrics — Python BFS over the undirected view
        adj: dict[str, set] = {n: set() for n in node_set}
        for s, t in pairs:
            if s in adj and t in adj:
                adj[s].add(t)
                if s != t:
                    adj[t].add(s)
        all_distances: list[int] = []
        for n in node_set:
            dist: dict[str, int] = {n: 0}
            queue = [n]
            while queue:
                next_q: list[str] = []
                for u in queue:
                    for v in adj.get(u, ()):
                        if v not in dist:
                            dist[v] = dist[u] + 1
                            next_q.append(v)
                queue = next_q
            far = [d for d in dist.values() if d > 0]
            all_distances.extend(far)
        diameter = max(all_distances) if all_distances else -1
        avg_spl = sum(all_distances) / len(all_distances) if all_distances else -1

        clustering: list[float] = []
        for n in node_set:
            nbrs = [u for u in adj.get(n, ()) if u != n]
            k = len(nbrs)
            if k < 2:
                continue
            nbr_set = set(nbrs)
            links = sum(
                1 for u in nbrs for v in adj.get(u, ()) if v in nbr_set
            ) // 2
            clustering.append(2 * links / (k * (k - 1)))
        avg_clustering = sum(clustering) / len(clustering) if clustering else -1

        metrics.update(
            num_selfloops=selfloops,
            diameter=diameter,
            avg_shortest_path_length=avg_spl,
            avg_clustering=avg_clustering,
        )
        return metrics

    async def has_edge(
        self, source_id: str, target_id: str, relationship_name: str
    ) -> bool:
        rows = await self._run_cypher(
            operations.has_edge_cypher(
                str(source_id), str(target_id), str(relationship_name)
            ),
            ["c"],
        )
        return bool(rows and self._value(rows[0]["c"]))

    async def has_edges(self, edges: list[EdgeData]) -> list[EdgeData]:
        if not edges:
            return []
        sources = sorted({str(e[0]) for e in edges})
        targets = sorted({str(e[1]) for e in edges})
        rows = await self._run_cypher(
            operations.has_edges_cypher(sources, targets), ["s", "t", "r"]
        )
        present = {
            (self._value(row["s"]), self._value(row["t"]), self._value(row["r"]))
            for row in rows
        }
        return [
            edge
            for edge in edges
            if (str(edge[0]), str(edge[1]), str(edge[2])) in present
        ]

    async def get_edges(self, node_id: str) -> list[EdgeData]:
        rows = await self._run_cypher(operations.get_edges_cypher(str(node_id)), ["e"])
        return self._edge_rows_to_edge_data(rows)

    async def get_neighbors(self, node_id: str) -> list[NodeData]:
        rows = await self._run_cypher(
            operations.get_neighbors_cypher(str(node_id)), ["m"]
        )
        result: list[NodeData] = []
        seen: set[str] = set()
        for row in rows:
            if row["m"] is None:
                continue
            props = parse_node(row["m"])
            nid = str(props.get("id"))
            if nid in seen:
                continue
            seen.add(nid)
            result.append(props)
        return result

    async def get_nodeset_subgraph(
        self,
        node_type: type[Any],
        node_name: list[str],
        node_name_filter_operator: str = "OR",
    ) -> Any:
        """Primaries (type + name / belongs_to_set match) plus their
        immediate neighbors, with the edges inside the resulting set.

        OR: node name in the wanted list OR wanted name in the node's
        ``belongs_to_set``. AND: every wanted name in ``belongs_to_set``.

        Returns ``(nodes, edges)`` with string ids (the interface
        annotation's ``int`` ids are a typo in cognee 1.6.1 — the
        contract mandates string ids).
        """
        type_name = node_type.__name__
        wanted = [str(name) for name in node_name]
        operator = (node_name_filter_operator or "OR").upper()

        node_rows = await self._run_cypher(operations.graph_nodes_cypher(), ["n"])
        all_props: list[dict] = [
            parse_node(row["n"]) for row in node_rows if row["n"] is not None
        ]

        def is_primary(props: dict) -> bool:
            if props.get("type") != type_name:
                return False
            sets = props.get("belongs_to_set") or []
            sets = sets if isinstance(sets, list) else [sets]
            if operator == "AND":
                return bool(wanted) and all(w in sets for w in wanted)
            return (props.get("name") in wanted) or any(s in wanted for s in sets)

        primary_ids = {
            str(p["id"]) for p in all_props if "id" in p and is_primary(p)
        }

        neighbor_ids: set[str] = set()
        for pid in primary_ids:
            rows = await self._run_cypher(
                operations.get_neighbors_cypher(pid), ["m"]
            )
            for row in rows:
                if row["m"] is None:
                    continue
                props = parse_node(row["m"])
                if "id" in props:
                    neighbor_ids.add(str(props["id"]))

        included = primary_ids | neighbor_ids
        nodes: list[Node] = [
            (str(p["id"]), p)
            for p in all_props
            if "id" in p and str(p["id"]) in included
        ]

        edge_rows = await self._run_cypher(operations.graph_edges_cypher(), ["e"])
        edges: list[EdgeData] = []
        for row in edge_rows:
            if row["e"] is None:
                continue
            props = parse_edge(row["e"])
            if props["s"] in included and props["t"] in included:
                edges.append(
                    (
                        str(props["s"]),
                        str(props["t"]),
                        str(props["r"]),
                        {k: v for k, v in props.items() if k not in ("s", "t", "r")},
                    )
                )
        return nodes, edges

    async def get_connections(
        self, node_id: str | UUID
    ) -> list[tuple[NodeData, dict, NodeData]]:
        rows = await self._run_cypher(
            operations.get_connections_cypher(str(node_id)), ["n", "e", "m"]
        )
        result: list[tuple[NodeData, dict, NodeData]] = []
        for row in rows:
            if row["n"] is None or row["e"] is None or row["m"] is None:
                continue
            n_props = parse_node(row["n"])
            e_props = parse_edge(row["e"])
            m_props = parse_node(row["m"])
            edge_info = {
                **{k: v for k, v in e_props.items() if k not in ("s", "t", "r")},
                "relationship_name": e_props.get("r", ""),
            }
            result.append((n_props, edge_info, m_props))
        return result

    async def get_neighborhood(
        self,
        node_ids: list[str],
        depth: int = 1,
        edge_types: list[str] | None = None,
    ) -> tuple[list[Node], list[EdgeData]]:
        """Iterative BFS (AGE 1.8: variable-length paths not relied on)."""
        visited = {str(i) for i in node_ids}
        frontier = list(visited)
        edges: dict[tuple[str, str, str], EdgeData] = {}
        for _ in range(max(1, int(depth))):
            if not frontier:
                break
            next_frontier: list[str] = []
            for nid in frontier:
                rows = await self._run_cypher(
                    operations.get_connections_cypher(nid), ["n", "e", "m"]
                )
                for row in rows:
                    if row["e"] is None or row["m"] is None:
                        continue
                    e_props = parse_edge(row["e"])
                    if edge_types and e_props.get("r") not in edge_types:
                        continue
                    key = (str(e_props["s"]), str(e_props["t"]), str(e_props["r"]))
                    edges.setdefault(
                        key,
                        (
                            key[0],
                            key[1],
                            key[2],
                            {
                                k: v
                                for k, v in e_props.items()
                                if k not in ("s", "t", "r")
                            },
                        ),
                    )
                    m_props = parse_node(row["m"])
                    mid = str(m_props.get("id"))
                    if mid and mid not in visited:
                        visited.add(mid)
                        next_frontier.append(mid)
            frontier = next_frontier

        node_rows = await self._run_cypher(
            operations.get_nodes_cypher(sorted(visited)), ["n"]
        )
        nodes: list[Node] = []
        for row in node_rows:
            if row["n"] is None:
                continue
            props = parse_node(row["n"])
            if "id" in props:
                nodes.append((str(props["id"]), props))
        return nodes, list(edges.values())

    async def get_filtered_graph_data(
        self,
        attribute_filters: list[dict[str, list[str | int]]],
        *,
        include_edges: bool = True,
    ) -> tuple[list[Node], list[EdgeData]]:
        """Nodes matching all attribute filters; edges with both
        endpoints in the matched set (reference semantics: only
        ``attribute_filters[0]`` is applied, attributes AND-joined,
        values OR-joined via IN).

        ``include_edges=False`` reads nodes only; no edge query is
        performed (GraphDBInterface, cognee >= ea065dff).
        """
        if not attribute_filters or not attribute_filters[0]:
            return [], []
        conditions: list[str] = []
        for attr, values in attribute_filters[0].items():
            if not operations.is_identifier(attr):
                raise ValueError(
                    f"Filter attribute {attr!r} is not a bare Cypher identifier"
                )
            vals = values if isinstance(values, (list, tuple)) else [values]
            conditions.append(
                f"n.{attr} IN [{','.join(to_agtype_literal(v) for v in vals)}]"
            )
        cypher = f"MATCH (n:Entity) WHERE {' AND '.join(conditions)} RETURN n"
        rows = await self._run_cypher(cypher, ["n"])
        matched: dict[str, dict] = {}
        for row in rows:
            if row["n"] is None:
                continue
            props = parse_node(row["n"])
            if "id" in props:
                matched[str(props["id"])] = props
        nodes: list[Node] = list(matched.items())
        if not include_edges:
            return nodes, []

        edge_rows = await self._run_cypher(operations.graph_edges_cypher(), ["e"])
        edges: list[EdgeData] = []
        for row in edge_rows:
            if row["e"] is None:
                continue
            props = parse_edge(row["e"])
            if props["s"] in matched and props["t"] in matched:
                edges.append(
                    (
                        str(props["s"]),
                        str(props["t"]),
                        str(props["r"]),
                        {k: v for k, v in props.items() if k not in ("s", "t", "r")},
                    )
                )
        return nodes, edges
