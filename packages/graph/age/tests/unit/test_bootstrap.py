"""Offline tests for the adapter's graph self-bootstrap (``_ensure_graph``).

The pool is faked with a connection that records every executed statement
and answers the catalog existence checks (``ag_graph`` / ``ag_label``)
from scripted state. No database is touched.

Key behavior under test: ``create_vlabel``/``create_elabel`` are only
issued when the per-graph label check finds the label missing — Postgres
logs label-exists at ERROR level, so a re-run against an existing graph
must not re-issue the CREATEs (IMPL.md: console must stay quiet).
"""

import pytest

import cognee_community_graph_adapter_age.age_adapter as age_adapter_module
from cognee_community_graph_adapter_age.age_adapter import AgeAdapter


class _Acquire:
    def __init__(self, conn):
        self._conn = conn

    async def __aenter__(self):
        return self._conn

    async def __aexit__(self, *exc):
        return False


class _FakePool:
    def __init__(self, conn):
        self._conn = conn

    def acquire(self):
        return _Acquire(self._conn)


class _FakeConn:
    def __init__(self, graph_exists=True, labels=(), fail_create_with=None):
        self.sql = []
        self._graph_exists = graph_exists
        self._labels = set(labels)
        self._fail_create_with = fail_create_with

    async def execute(self, sql, *args):
        if self._fail_create_with and "create_" in sql and "label" in sql:
            raise age_adapter_module.asyncpg.PostgresError(self._fail_create_with)
        self.sql.append(sql)

    async def fetchval(self, sql, *args):
        if "FROM ag_catalog.ag_graph WHERE name" in sql:
            return 1 if self._graph_exists else None
        if "FROM ag_catalog.ag_label" in sql:
            graph_name, label_name = args
            if not self._graph_exists:
                return None
            return 1 if label_name in self._labels else None
        raise AssertionError(f"unexpected fetchval: {sql}")


def _build(**overrides):
    kwargs = dict(
        graph_database_url=None,
        graph_database_username="u",
        graph_database_password="p",
        graph_database_port="5432",
        graph_database_key=None,
        database_name=None,
        graph_database_host="age-host",
        graph_database_dbname="agedb",
    )
    kwargs.update(overrides)
    return AgeAdapter(**kwargs)


def _adapter_with(conn):
    adapter = _build()
    adapter._pool = _FakePool(conn)  # type: ignore[reportAttributeAccessIssue]
    return adapter


class TestBootstrapLabelGuard:
    async def test_existing_labels_no_create_issued(self):
        conn = _FakeConn(graph_exists=True, labels={"Entity", "EDGE"})
        adapter = _adapter_with(conn)
        await adapter._ensure_graph()
        assert not any("create_graph" in s for s in conn.sql)
        assert not any("create_vlabel" in s for s in conn.sql)
        assert not any("create_elabel" in s for s in conn.sql)
        assert adapter._graph_ensured is True

    async def test_fresh_graph_creates_graph_and_labels(self):
        conn = _FakeConn(graph_exists=False, labels=set())
        adapter = _adapter_with(conn)
        await adapter._ensure_graph()
        assert any("create_graph" in s for s in conn.sql)
        assert any("create_vlabel" in s for s in conn.sql)
        assert any("create_elabel" in s for s in conn.sql)

    async def test_partial_labels_only_missing_created(self):
        conn = _FakeConn(graph_exists=True, labels={"Entity"})
        adapter = _adapter_with(conn)
        await adapter._ensure_graph()
        assert not any("create_vlabel" in s for s in conn.sql)
        assert any("create_elabel" in s for s in conn.sql)

    async def test_race_backstop_still_swallowed(self):
        # Check says missing (another adapter won the race between check
        # and CREATE) — the ERROR-level "already exists" must still be
        # swallowed, anything else must raise.
        conn = _FakeConn(
            graph_exists=True,
            labels=set(),
            fail_create_with='label "Entity" already exists',
        )
        adapter = _adapter_with(conn)
        await adapter._ensure_graph()  # must not raise
        assert adapter._graph_ensured is True

    async def test_non_exists_error_still_raises(self):
        conn = _FakeConn(
            graph_exists=True,
            labels=set(),
            fail_create_with="permission denied for schema age_test",
        )
        adapter = _adapter_with(conn)
        with pytest.raises(Exception, match="permission denied"):
            await adapter._ensure_graph()
        assert adapter._graph_ensured is False
