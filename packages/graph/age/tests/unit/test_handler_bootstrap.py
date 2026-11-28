"""Offline tests for the dataset handler's ``_bootstrap_graph``.

The real function runs (``asyncpg.connect`` is replaced with a factory
returning a recording fake connection); only the network is faked.
Same contract as the adapter's ``_ensure_graph`` (tests/unit/
test_bootstrap.py): label CREATEs are pre-checked per graph and only
issued when missing, so a re-run against an existing graph stays quiet
in the Postgres log (AGE logs label-exists at ERROR level).
"""

import pytest

import cognee_community_graph_adapter_age.AgeDatasetDatabaseHandler as handler_module


class _FakeHandlerConn:
    def __init__(self, graph_exists=True, labels=(), fail_create_with=None):
        self.sql = []
        self.closed = False
        self._graph_exists = graph_exists
        self._labels = set(labels)
        self._fail_create_with = fail_create_with

    async def execute(self, sql, *args):
        if self._fail_create_with and "create_" in sql and "label" in sql:
            raise handler_module.asyncpg.PostgresError(self._fail_create_with)
        self.sql.append(sql)

    async def fetchval(self, sql, *args):
        if "FROM ag_catalog.ag_graph WHERE name" in sql:
            return 1 if self._graph_exists else None
        if "FROM ag_catalog.ag_label" in sql:
            _, label_name = args
            if not self._graph_exists:
                return None
            return 1 if label_name in self._labels else None
        raise AssertionError(f"unexpected fetchval: {sql}")

    async def close(self):
        self.closed = True


@pytest.fixture
def fake_conn(monkeypatch):
    """Route the handler's ``asyncpg.connect`` to a scripted fake.

    ``_bootstrap_graph`` builds its DSN from the GRAPH_DATABASE_* env
    (``_dsn``) before connecting — set placeholder values (the fake
    ignores the DSN) and clear the lru-cached graph config so the env
    is picked up.
    """
    monkeypatch.setenv("GRAPH_DATABASE_HOST", "fake-host")
    monkeypatch.setenv("GRAPH_DATABASE_PORT", "5432")
    monkeypatch.setenv("GRAPH_DATABASE_USERNAME", "u")
    monkeypatch.setenv("GRAPH_DATABASE_" + "PASSWORD", "p")
    monkeypatch.setenv("GRAPH_DATABASE_DBNAME", "db")
    from cognee.infrastructure.databases.graph.config import get_graph_config

    get_graph_config.cache_clear()

    holder = {}

    async def fake_connect(dsn, **kwargs):
        return holder["conn"]

    monkeypatch.setattr(handler_module.asyncpg, "connect", fake_connect)

    def set_conn(conn):
        holder["conn"] = conn

    yield set_conn
    get_graph_config.cache_clear()


class TestHandlerBootstrapLabelGuard:
    async def test_existing_labels_no_create_issued(self, fake_conn):
        conn = _FakeHandlerConn(graph_exists=True, labels={"Entity", "EDGE"})
        fake_conn(conn)
        await handler_module._bootstrap_graph("cognee_abc123")
        assert not any("create_graph" in s for s in conn.sql)
        assert not any("create_vlabel" in s for s in conn.sql)
        assert not any("create_elabel" in s for s in conn.sql)
        assert conn.closed is True

    async def test_fresh_graph_creates_graph_and_labels(self, fake_conn):
        conn = _FakeHandlerConn(graph_exists=False, labels=set())
        fake_conn(conn)
        await handler_module._bootstrap_graph("cognee_abc123")
        assert any("create_graph" in s for s in conn.sql)
        assert any("create_vlabel" in s for s in conn.sql)
        assert any("create_elabel" in s for s in conn.sql)

    async def test_partial_labels_only_missing_created(self, fake_conn):
        conn = _FakeHandlerConn(graph_exists=True, labels={"Entity"})
        fake_conn(conn)
        await handler_module._bootstrap_graph("cognee_abc123")
        assert not any("create_vlabel" in s for s in conn.sql)
        assert any("create_elabel" in s for s in conn.sql)

    async def test_race_backstop_still_swallowed(self, fake_conn):
        conn = _FakeHandlerConn(
            graph_exists=True,
            labels=set(),
            fail_create_with='label "Entity" already exists',
        )
        fake_conn(conn)
        await handler_module._bootstrap_graph("cognee_abc123")  # must not raise
        assert conn.closed is True
