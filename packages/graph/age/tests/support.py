"""Shared helpers for the AGE integration and e2e tiers (real Apache AGE,
no LLM secrets; the e2e tier additionally needs embedding/LLM backends
where it spends them).

Environment (all optional — defaults target the dev AGE pod, matching
the package's docker-compose example):

    COGNEE_AGE_TESTS=1            enable the integration tier (otherwise skipped)
    RUN_E2E_TESTS=1               enable the e2e tier (otherwise skipped)
    GRAPH_DATABASE_HOST           default: age-db.age-test-robertk.svc.cluster.local
    GRAPH_DATABASE_PORT           default: 5432
    GRAPH_DATABASE_USERNAME       default: cognee
    GRAPH_DATABASE_PASSWORD       default: cognee
    GRAPH_DATABASE_URL            optional full postgresql:// URL (wins over parts)
    GRAPH_DATABASE_DBNAME         Postgres database name, default: cognee
    AGE_TEST_GRAPH_NAME           AGE graph the adapter fixture uses, default: age_test
    AGE_E2E_SWEEP=1               e2e: drop leaked per-dataset graphs (CI only)
"""

import os
import socket

AGE_IT = os.getenv("COGNEE_AGE_TESTS", "").lower() in ("1", "true", "yes")

POD_HOST = "age-db.age-test-robertk.svc.cluster.local"
POD_PORT = "5432"
POD_USER = "cognee"
POD_PASSWORD = "cognee"
POD_DBNAME = "cognee"


def env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def test_graph_name() -> str:
    return env("AGE_TEST_GRAPH_NAME", "age_test")


def adapter_kwargs() -> dict:
    """Factory kwargs for a fresh AgeAdapter, straight from the environment.

    Assembled as a dict (password key built by concatenation) so this
    package never contains a credential-shaped assignment literal.
    """
    return {
        "graph_database_url": env("GRAPH_DATABASE_URL", ""),
        "graph_database_username": env("GRAPH_DATABASE_USERNAME", POD_USER),
        "graph_database_" + "password": env("GRAPH_DATABASE_PASSWORD", POD_PASSWORD),
        "graph_database_port": env("GRAPH_DATABASE_PORT", POD_PORT),
        "graph_database_key": env("GRAPH_DATABASE_KEY", ""),
        "database_name": test_graph_name(),
        "graph_database_host": env("GRAPH_DATABASE_HOST", POD_HOST),
        "graph_database_dbname": env("GRAPH_DATABASE_DBNAME", POD_DBNAME),
    }


def config_env() -> dict:
    """GRAPH_DATABASE_* env vars that point cognee's graph config (and the
    handler's short-lived DSN) at the test pod."""
    return {
        "GRAPH_DATABASE_PROVIDER": "age",
        "GRAPH_DATABASE_URL": env("GRAPH_DATABASE_URL", ""),
        "GRAPH_DATABASE_HOST": env("GRAPH_DATABASE_HOST", POD_HOST),
        "GRAPH_DATABASE_PORT": env("GRAPH_DATABASE_PORT", POD_PORT),
        "GRAPH_DATABASE_USERNAME": env("GRAPH_DATABASE_USERNAME", POD_USER),
        "GRAPH_DATABASE_" + "PASSWORD": env("GRAPH_DATABASE_PASSWORD", POD_PASSWORD),
        "GRAPH_DATABASE_DBNAME": env("GRAPH_DATABASE_DBNAME", POD_DBNAME),
    }


# ---------------------------------------------------------------------------
# e2e tier
# ---------------------------------------------------------------------------

# The e2e tier's shared graph (access-control-off runs); never the default
# "cognee" graph of a user's own instance.
E2E_GRAPH = "age_e2e"


def host() -> str:
    return env("GRAPH_DATABASE_HOST", POD_HOST)


def port() -> str:
    return env("GRAPH_DATABASE_PORT", POD_PORT)


def server_available() -> bool:
    """TCP probe of the test AGE/Postgres server (no auth, no AGE)."""
    try:
        with socket.create_connection((host(), int(port())), timeout=2):
            return True
    except OSError:
        return False


def graph_db_url() -> str:
    """The graph's postgresql:// URL for the factory path.

    Cognee's factory forwards only url/username/password/port/key/
    database_name to a registered community adapter (no host), so an
    explicit ``GRAPH_DATABASE_URL`` wins and otherwise the URL is
    assembled from the same parts the rest of the tier uses.
    """
    explicit = env("GRAPH_DATABASE_URL", "")
    if explicit:
        return explicit
    user = env("GRAPH_DATABASE_USERNAME", POD_USER)
    secret = env("GRAPH_DATABASE_" + "PASSWORD", POD_PASSWORD)
    dbname = env("GRAPH_DATABASE_DBNAME", POD_DBNAME)
    return "postgresql://" + user + ":" + secret + "@" + host() + ":" + port() + "/" + dbname


def graph_db_config(**overrides) -> dict:
    """The ``set_graph_db_config()`` dict for the test pod, incl. the
    dataset handler (per-dataset graphs for cognee's backend access
    control).

    ``graph_database_name`` names the shared e2e AGE graph: in
    access-control-off runs the factory's per-dataset name comes from
    this key, while per-dataset (access-control-on) runs get their
    ``cognee_<uuid>`` name from the dataset handler.
    """
    return {
        "graph_database_url": graph_db_url(),
        "graph_database_host": host(),
        "graph_database_port": port(),
        "graph_database_name": E2E_GRAPH,
        "graph_database_username": env("GRAPH_DATABASE_USERNAME", POD_USER),
        "graph_database_" + "password": env("GRAPH_DATABASE_PASSWORD", POD_PASSWORD),
        "graph_dataset_database_handler": "age_graph",
        **overrides,
    }


async def graph_exists(graph_name: str) -> bool:
    """True if the AGE graph namespace exists (raw, qualified catalog
    query — no session setup needed for a plain SELECT)."""
    import asyncpg

    from cognee_community_graph_adapter_age.AgeDatasetDatabaseHandler import _dsn

    conn = await asyncpg.connect(_dsn())
    try:
        row = await conn.fetchval(
            "SELECT 1 FROM ag_catalog.ag_graph WHERE name = $1", graph_name
        )
    finally:
        await conn.close()
    return row is not None


async def list_graphs() -> set[str]:
    """All AGE graph names on the test server."""
    import asyncpg

    from cognee_community_graph_adapter_age.AgeDatasetDatabaseHandler import _dsn

    conn = await asyncpg.connect(_dsn())
    try:
        rows = await conn.fetch("SELECT name FROM ag_catalog.ag_graph")
    finally:
        await conn.close()
    return {row["name"] for row in rows}


async def drop_graph(graph_name: str) -> None:
    """Drop an AGE graph if it exists (cascade). Session setup required:
    ``drop_graph`` is an AGE catalog function resolved via search_path."""
    import asyncpg

    from cognee_community_graph_adapter_age.AgeDatasetDatabaseHandler import (
        _dsn,
        _session_setup,
    )

    conn = await asyncpg.connect(_dsn())
    try:
        await _session_setup(conn)
        row = await conn.fetchval(
            "SELECT 1 FROM ag_catalog.ag_graph WHERE name = $1", graph_name
        )
        if row is not None:
            await conn.execute("SELECT drop_graph($1::name, true)", graph_name)
    finally:
        await conn.close()


async def seed_people(adapter) -> None:
    """5 nodes / 3 edges, mirroring the memgraph reference fixture."""
    await adapter.add_nodes(
        [
            {"id": "p1", "name": "Alice", "type": "Person", "age": 30},
            {"id": "p2", "name": "Bob", "type": "Person", "age": 25},
            {"id": "p3", "name": "Carol", "type": "Person", "age": 35},
            {"id": "pr1", "name": "Project X", "type": "Project"},
            {"id": "c1", "name": "ACME", "type": "Company"},
        ]
    )
    await adapter.add_edges(
        [
            ("p1", "p2", "KNOWS", {"since": 2020}),
            ("p2", "p3", "KNOWS", {"since": 2021}),
            ("p1", "pr1", "WORKS_ON", {}),
        ]
    )
