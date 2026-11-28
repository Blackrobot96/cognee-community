"""Offline tests for the asyncpg pool lifecycle (initialize / close).

AGE sessions need per-connection setup: ``LOAD 'age'`` and
``SET search_path = ag_catalog, "$user", public`` (IMPL.md risk table —
a pool reconnect must re-run this, hence the pool ``init`` callback).

The pool is faked: ``asyncpg.create_pool`` on the adapter module's
asyncpg reference is monkeypatched, and the per-connection init callback
is invoked directly against a fake connection that records the SQL it
executes. No database is touched.
"""

import pytest

import cognee_community_graph_adapter_age.age_adapter as age_adapter_module
from cognee_community_graph_adapter_age.age_adapter import AgeAdapter


class _FakeConn:
    def __init__(self):
        self.sql = []

    async def execute(self, sql, *args):
        self.sql.append(sql)

    async def reset(self):
        # stands in for Connection.reset() (the default pool reset query)
        self.sql.append("<RESET>")


class _FakePool:
    def __init__(self, dsn=None, init=None, **kwargs):
        self.dsn = dsn
        self.init = init
        self.kwargs = kwargs
        self.closed = False

    async def close(self):
        self.closed = True


@pytest.fixture
def pool_env(monkeypatch):
    """Replace asyncpg.create_pool with a factory that records pools."""
    pools = []

    async def fake_create_pool(**kwargs):
        pool = _FakePool(**kwargs)
        pools.append(pool)
        return pool

    monkeypatch.setattr(age_adapter_module.asyncpg, "create_pool", fake_create_pool)
    return pools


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


class TestPoolLifecycle:
    async def test_initialize_creates_pool_with_resolved_dsn(self, pool_env):
        adapter = _build()
        await adapter.initialize()
        assert len(pool_env) == 1
        assert pool_env[0].dsn == adapter.connection_string
        assert "age-host" in adapter.connection_string
        assert "agedb" in adapter.connection_string
        # per-connection AGE session setup wired into the pool
        # (bound methods compare by underlying function + self, `is` would
        # create a fresh wrapper on each attribute access)
        assert pool_env[0].init is not None
        assert pool_env[0].init.__func__ is adapter._pool_init.__func__
        assert pool_env[0].init.__self__ is adapter

    async def test_initialize_is_idempotent(self, pool_env):
        adapter = _build()
        await adapter.initialize()
        await adapter.initialize()
        assert len(pool_env) == 1
        assert adapter._pool is pool_env[0]

    async def test_pool_init_sets_age_session(self):
        adapter = _build()
        conn = _FakeConn()
        await adapter._pool_init(conn)
        assert conn.sql[0] == "LOAD 'age'"
        assert conn.sql[1] == 'SET search_path = ag_catalog, "$user", public'

    async def test_pool_reset_preserves_age_session(self):
        # asyncpg's DEFAULT pool reset runs RESET ALL, which restores every
        # session GUC to its default — wiping the search_path AGE needs
        # (verified live: acquires after a release land with the default
        # search_path and ag_catalog functions stop resolving). The pool must
        # be created with a reset that re-applies the AGE session setup.
        adapter = _build()
        conn = _FakeConn()
        await adapter._pool_reset(conn)
        assert conn.sql[0] == "<RESET>"
        assert conn.sql[1] == "LOAD 'age'"
        assert conn.sql[2] == 'SET search_path = ag_catalog, "$user", public'

    async def test_pool_created_with_session_preserving_reset(self, pool_env):
        adapter = _build()
        await adapter.initialize()
        reset = pool_env[0].kwargs.get("reset")
        assert reset is not None
        assert reset.__func__ is adapter._pool_reset.__func__
        assert reset.__self__ is adapter

    async def test_close_closes_pool(self, pool_env):
        adapter = _build()
        await adapter.initialize()
        await adapter.close()
        assert pool_env[0].closed is True

    async def test_close_is_idempotent(self, pool_env):
        adapter = _build()
        await adapter.initialize()
        await adapter.close()
        await adapter.close()  # must not raise
        assert pool_env[0].closed is True


class TestPoolInitSkipLoad:
    """``skip_load`` — cherry-picked from the official Apache AGE driver's
    ``connect(skip_load=True)`` (Apache-2.0, apache/age drivers/python):
    on managed Postgres hosts AGE is often loaded server-wide via
    ``shared_preload_libraries``, where a per-session ``LOAD 'age'``
    fails. ``skip_load`` skips only the LOAD statement; the search_path
    setup always applies (Postgres ignores absent schemas in
    search_path)."""

    async def test_skip_load_true_omits_load(self):
        adapter = _build(skip_load=True)
        conn = _FakeConn()
        await adapter._pool_init(conn)
        assert conn.sql == ['SET search_path = ag_catalog, "$user", public']

    async def test_graph_database_skip_load_kwarg(self):
        # the factory-prefixed spelling wins over the plain one
        adapter = _build(graph_database_skip_load=True, skip_load=False)
        conn = _FakeConn()
        await adapter._pool_init(conn)
        assert conn.sql == ['SET search_path = ag_catalog, "$user", public']

    @pytest.mark.parametrize("value", ["true", "1", "yes", "on", "TRUE"])
    async def test_string_truthy_values(self, value):
        adapter = _build(skip_load=value)
        conn = _FakeConn()
        await adapter._pool_init(conn)
        assert "LOAD 'age'" not in conn.sql

    @pytest.mark.parametrize("value", ["false", "0", "no", "off", ""])
    async def test_string_falsy_values(self, value):
        adapter = _build(skip_load=value)
        conn = _FakeConn()
        await adapter._pool_init(conn)
        assert conn.sql[0] == "LOAD 'age'"

    async def test_unknown_string_raises(self):
        with pytest.raises(ValueError):
            _build(skip_load="maybe")

    async def test_default_loads_age(self):
        adapter = _build()
        conn = _FakeConn()
        await adapter._pool_init(conn)
        assert conn.sql[0] == "LOAD 'age'"
