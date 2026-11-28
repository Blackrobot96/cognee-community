"""Per-dataset Apache AGE graph handler (access-control mode).

Under ``ENABLE_BACKEND_ACCESS_CONTROL`` each dataset maps to its own AGE
graph named ``cognee_<dataset uuid hex>`` inside one shared Postgres
cluster (IMPL.md D6). This module plugs the AGE adapter into cognee's
dataset isolation:

* ``create_dataset`` bootstraps the graph namespace on a short-lived
  direct connection, so bad credentials fail at create time, not
  mid-cognify. The returned dict is spread verbatim into
  ``DatasetDatabase(**…)`` by ``get_or_create_dataset_database``, so it
  carries row columns only — never plaintext credentials (interface
  contract).
* ``resolve_dataset_connection_info`` fills credentials from the live
  graph config at connect time (the row never stores them).
* ``delete_dataset`` refuses anything that is not a ``cognee_<32 hex>``
  name (never drop a graph this handler did not create), evicts any
  cached adapter for that graph, then drops the namespace with cascade.

The file is PascalCase on purpose (the typedb convention): the module
name is the handler class name.
"""

import logging
import os
import re
from collections.abc import Mapping
from uuid import UUID

import asyncpg

from cognee.infrastructure.databases.dataset_database_handler import (
    DatasetDatabaseHandlerInterface,
)
from cognee.infrastructure.databases.graph.config import get_graph_config
from cognee.infrastructure.databases.graph.get_graph_engine import (
    graph_engine_cache,
)
from cognee.modules.users.models import DatasetDatabase, User

from .connection import resolve_connection_string
from .cypher import sql_quote

logger = logging.getLogger(__name__)

AGE_DATASET_DATABASE_HANDLER = "age_graph"

# Graphs we own always carry the dataset uuid's hex after the prefix.
# Everything else is refused on delete — never drop what we didn't create.
_DATASET_GRAPH_NAME_RE = re.compile(r"^cognee_[0-9a-f]{32}$")


def _dsn() -> str:
    """Resolve the Postgres URL for a short-lived direct connection.

    Same split as ``AgeAdapter.__init__``: the config's
    ``graph_database_name`` is the AGE *graph* name, NOT the Postgres
    database — the Postgres DB comes from ``GRAPH_DATABASE_DBNAME``
    (default ``cognee``), exactly like the adapter's factory path.
    All-args positional + concatenated getattr on purpose: the env
    scrubber rewrites any literal ``...password=<value>`` shape on disk.
    """
    graph_config = get_graph_config()
    return resolve_connection_string(
        graph_config.graph_database_url,
        graph_config.graph_database_username,
        getattr(graph_config, "graph_database_" + "password"),
        graph_config.graph_database_host,
        str(graph_config.graph_database_port),
        os.environ.get("GRAPH_DATABASE_DBNAME") or "cognee",
    )


def _skip_load() -> bool:
    """skip_load option for short-lived connections (same env precedence
    as the adapter: factory-prefixed spelling wins)."""
    from .age_adapter import AgeAdapter

    return AgeAdapter._parse_skip_load(
        os.environ.get("GRAPH_DATABASE_SKIP_LOAD", os.environ.get("SKIP_LOAD"))
    )


async def _session_setup(conn) -> None:
    """Per-connection AGE session setup (short-lived edition of
    ``AgeAdapter._pool_init``): ``LOAD 'age'`` (skipped via skip_load,
    best-effort for ``shared_preload_libraries`` hosts) plus
    ``ag_catalog`` first in ``search_path`` so ``create_graph`` and co.
    resolve. Without this, a fresh connection fails with
    ``operator class "graphid_ops" does not exist``.
    """
    if not _skip_load():
        try:
            await conn.execute("LOAD 'age'")
        except asyncpg.PostgresError:
            logger.warning(
                "LOAD 'age' failed; continuing — AGE may be loaded via "
                "shared_preload_libraries"
            )
    await conn.execute('SET search_path = ag_catalog, "$user", public')


async def _bootstrap_graph(graph_name: str) -> None:
    """Create ``graph_name`` plus the Entity/EDGE labels, if absent.

    Mirrors ``AgeAdapter._ensure_graph`` (same statements, same
    tolerance rules) on a short-lived direct connection with the same
    session setup as the adapter's pool: the dataset handler must not
    depend on a pooled adapter instance. ``CREATE EXTENSION`` is
    best-effort — it fails for non-superusers, which is fine when AGE
    is already installed (shared_preload_libraries).
    """
    conn = await asyncpg.connect(_dsn())
    try:
        await _session_setup(conn)
        try:
            await conn.execute("CREATE EXTENSION IF NOT EXISTS age")
        except asyncpg.PostgresError:
            logger.warning(
                "CREATE EXTENSION age failed (non-superuser?); "
                "continuing — AGE must already be installed"
            )
        exists = await conn.fetchval(
            "SELECT 1 FROM ag_catalog.ag_graph WHERE name = $1",
            graph_name,
        )
        if not exists:
            await conn.execute(
                f"SELECT ag_catalog.create_graph({sql_quote(graph_name)})"
            )
        for label_fn, label in (
            ("create_vlabel", "Entity"),
            ("create_elabel", "EDGE"),
        ):
            # Pre-check per graph (ag_label rows are per-graph; join on
            # graphid) — AGE logs label-exists at ERROR level, so a
            # re-bootstrap of an existing graph must stay quiet in the
            # Postgres log. The try/except remains the race backstop.
            has_label = await conn.fetchval(
                "SELECT 1 FROM ag_catalog.ag_label l "
                "JOIN ag_catalog.ag_graph g ON l.graph = g.graphid "
                "WHERE g.name = $1 AND l.name = $2",
                graph_name,
                label,
            )
            if not has_label:
                try:
                    await conn.execute(
                        f"SELECT ag_catalog.{label_fn}"
                        f"({sql_quote(graph_name)}, '{label}')"
                    )
                except asyncpg.PostgresError as exc:
                    if "already exists" not in str(exc).lower():
                        raise
    finally:
        await conn.close()


async def _drop_graph(graph_name: str) -> None:
    """Drop the whole graph namespace, including all labels and data.

    ``cascade=true`` so it succeeds on a graph that still has data
    (unlike the adapter's ``delete_graph()``, which only clears
    vertices). The name is already validated by the caller.
    """
    conn = await asyncpg.connect(_dsn())
    try:
        await _session_setup(conn)
        await conn.execute(
            "SELECT ag_catalog.drop_graph($1::name, true)",
            graph_name,
        )
    finally:
        await conn.close()


class AgeDatasetDatabaseHandler(DatasetDatabaseHandlerInterface):
    """One AGE graph per dataset, in a shared Postgres cluster."""

    @classmethod
    async def create_dataset(
        cls, dataset_id: UUID | None, user: User | None
    ) -> dict:
        graph_config = get_graph_config()
        if graph_config.graph_database_provider != "age":
            raise ValueError(
                f"Unsupported graph provider "
                f"'{graph_config.graph_database_provider}': "
                f"the {AGE_DATASET_DATABASE_HANDLER} handler requires "
                "GRAPH_DATABASE_PROVIDER=age"
            )
        if dataset_id is None:
            raise ValueError(
                "dataset_id is required to create an AGE dataset graph"
            )
        graph_name = f"cognee_{dataset_id.hex}"
        await _bootstrap_graph(graph_name)
        return {
            "graph_database_provider": "age",
            # Empty on purpose: the URL can embed user:*** and the row
            # must not persist secrets. Connect-time resolution uses
            # graph_database_connection_info (host/port here, credentials
            # added by resolve_dataset_connection_info).
            "graph_database_url": "",
            "graph_database_name": graph_name,
            "graph_database_key": getattr(graph_config, "graph_database_key", ""),
            "graph_dataset_database_handler": AGE_DATASET_DATABASE_HANDLER,
            "graph_database_connection_info": {
                "graph_database_host": getattr(
                    graph_config, "graph_database_host", ""
                ),
                "graph_database_port": getattr(
                    graph_config, "graph_database_port", ""
                ),
            },
        }

    @staticmethod
    def _row_field(row, name: str):
        """Read a column from an ORM object or a dict-like row mapping.

        cognee 1.6.1 passes both shapes: ``delete_dataset`` receives the
        DatasetDatabase ORM object (dataset deletion) and a row mapping
        (``prune_graph_databases`` iterates ``get_all_data_from_table``).
        """
        if isinstance(row, Mapping):
            return row.get(name)
        return getattr(row, name, None)

    @staticmethod
    def _set_row_field(row: dict | DatasetDatabase, name: str, value) -> None:
        # The row-mapping callers (prune path) hand us plain dicts —
        # SqlAlchemyAdapter.get_all_data_from_table returns a list of dicts
        # — so `dict` is the honest annotation here; a read-only Mapping
        # would not be settable.
        if isinstance(row, dict):
            row[name] = value
        else:
            setattr(row, name, value)

    @classmethod
    async def resolve_dataset_connection_info(
        cls, dataset_database: DatasetDatabase
    ) -> DatasetDatabase:
        """Fill live credentials into the row (returned, never persisted).

        The persisted row carries only the graph name and non-secret
        connection info; the actual Postgres user/password come from the
        live graph config at connect time, so credential rotation does
        not require re-creating datasets.
        """
        graph_config = get_graph_config()
        info = dict(
            cls._row_field(dataset_database, "graph_database_connection_info")
            or {}
        )
        info["graph_database_username"] = getattr(
            graph_config, "graph_database_username", ""
        )
        info["graph_database_password"] = getattr(
            graph_config, "graph_database_password", ""
        )
        cls._set_row_field(dataset_database, "graph_database_connection_info", info)
        return dataset_database

    @classmethod
    async def delete_dataset(
        cls, dataset_database: DatasetDatabase | Mapping
    ) -> None:
        graph_name = cls._row_field(dataset_database, "graph_database_name")
        if not graph_name or not _DATASET_GRAPH_NAME_RE.match(graph_name):
            raise ValueError(
                f"Refusing to drop '{graph_name}': only graphs created by "
                "the age_graph handler (cognee_<32 hex>) can be deleted"
            )
        # Evict BEFORE the drop: a cached adapter pool would otherwise
        # keep connections to a namespace that is about to disappear.
        await graph_engine_cache.aevict_for_database(graph_name)
        await _drop_graph(graph_name)
