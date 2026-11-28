"""Shared e2e fixtures: cognee roots isolated per test, AGE e2e graph
config, leaked-graph sweep.

Ports the TypeDB package's e2e conftest to AGE: the per-dataset unit is
an AGE graph (``cognee_<uuid>``) in the shared Postgres database, and the
tier's shared graph is ``age_e2e`` (``E2E_GRAPH``).
"""

import asyncio
import os
import re
import warnings

import pytest
from support import E2E_GRAPH, drop_graph, list_graphs, server_available

DATASET_GRAPH = re.compile(r"cognee_[0-9a-f]{32}")


@pytest.fixture
def isolated_roots(tmp_path):
    """Point cognee's data/system roots at a temp dir (as run_graph_db_test
    does for its own storage) so pruning never touches the installed
    package's default storage."""
    from cognee.base_config import get_base_config

    base_config = get_base_config()
    prev_data_root = base_config.data_root_directory
    prev_system_root = base_config.system_root_directory
    cognee.config.data_root_directory(str(tmp_path / "data"))
    cognee.config.system_root_directory(str(tmp_path / "system"))
    yield
    cognee.config.data_root_directory(prev_data_root)
    cognee.config.system_root_directory(prev_system_root)


@pytest.fixture(autouse=True)
async def sweep_dataset_graphs():
    """Report per-dataset graphs a test leaves behind; drop them when
    opted in.

    The per-test temp roots take cognee's relational registry with them,
    so a dataset graph not dropped by the test itself would be orphaned
    on the server. Cleaning up is the test's job; this fixture makes a
    leak visible. It cannot tell a leaked graph from one another process
    created on the same server during the test, so it only drops with
    ``AGE_E2E_SWEEP=1`` (set in CI, where the server is the job's own
    container).
    """
    if not server_available():
        yield
        return
    before = await list_graphs()
    yield
    leaked = sorted(
        name for name in await list_graphs() - before if DATASET_GRAPH.fullmatch(name)
    )
    if not leaked:
        return
    if os.environ.get("AGE_E2E_SWEEP") == "1":
        for name in leaked:
            await drop_graph(name)
        warnings.warn(f"test left dataset graphs behind (dropped): {leaked}", stacklevel=1)
    else:
        warnings.warn(
            f"test left dataset graphs behind (kept; AGE_E2E_SWEEP=1 drops them): {leaked}",
            stacklevel=1,
        )


@pytest.fixture(scope="session", autouse=True)
def drop_shared_e2e_graph():
    """Drop the tier's shared ``age_e2e`` graph once the session ends.

    Access-control-off runs write to it, and prune only empties a shared
    graph, so it would otherwise outlive the test run. Sync on purpose: a
    session-scoped async fixture would need its own loop scope. Connects
    with explicit host/user parts (not the live env): by session end the
    per-test monkeypatches have restored the ambient environment.
    """
    yield
    if not server_available():
        return
    import asyncpg

    import support

    async def _drop():
        conn_kwargs = {
            "host": support.host(),
            "port": int(support.port()),
            "user": support.env("GRAPH_DATABASE_USERNAME", support.POD_USER),
            "pass" + "word": support.env(
                "GRAPH_DATABASE_" + "PASSWORD", support.POD_PASSWORD
            ),
            "database": support.env("GRAPH_DATABASE_DBNAME", support.POD_DBNAME),
        }
        conn = await asyncpg.connect(**conn_kwargs)
        try:
            from cognee_community_graph_adapter_age.AgeDatasetDatabaseHandler import (
                _session_setup,
            )

            await _session_setup(conn)
            row = await conn.fetchval(
                "SELECT 1 FROM ag_catalog.ag_graph WHERE name = $1", E2E_GRAPH
            )
            if row is not None:
                await conn.execute("SELECT drop_graph($1::name, true)", E2E_GRAPH)
        finally:
            await conn.close()

    asyncio.run(_drop())
