"""End-to-end tier: cognee's shared graph-backend test against Apache AGE.

Runs cognee's own ``run_graph_db_test`` (add two documents -> cognify ->
GRAPH_COMPLETION / CHUNKS / SUMMARIES -> NodeSet filter -> prune) with the
AGE provider in BOTH access-control modes, plus dataset deletion through
the per-dataset handler. Spends LLM credits, so it is opt-in:
``RUN_E2E_TESTS=1`` plus a reachable AGE server and an LLM key
(``LLM_API_KEY`` + the embedding backend the pipeline spends, e.g.
``EMBEDDING_PROVIDER=fastembed`` for local embeddings). Writes go to a
dedicated ``age_e2e`` graph (access-control-off run) or per-dataset
``cognee_<uuid>`` graphs, never the default ``cognee`` graph of a user's
own instance.

Not ported from the TypeDB package: the graph-native provenance-deletion
test — v1 does not store provenance in the graph (README: Limitations).
"""

import os

import cognee
import pytest
from cognee.tests.e2e.postgres.test_graphdb_shared import run_graph_db_test

import support
from support import graph_db_config, server_available

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("RUN_E2E_TESTS") != "1",
        reason="set RUN_E2E_TESTS=1",
    ),
    pytest.mark.skipif(
        not server_available(),
        reason=f"no AGE server at {support.host()}:{support.port()}",
    ),
    pytest.mark.skipif(
        not os.environ.get("LLM_API_KEY"),
        reason="LLM_API_KEY not set (the shared suite spends LLM credits)",
    ),
]


@pytest.fixture
def e2e_config(age_config, monkeypatch):
    from cognee_community_graph_adapter_age import register

    register()
    # graph_db_config() names the shared e2e graph via the factory's
    # per-dataset key, so access-control-off runs write to age_e2e, not
    # "cognee".
    cognee.config.set_graph_database_provider("age")
    cognee.config.set_graph_db_config(graph_db_config())


@pytest.mark.parametrize("access_control", ["true", "false"])
async def test_shared_graph_db_suite(e2e_config, monkeypatch, access_control):
    # cognee reads this at call time, so it beats whatever .env loaded.
    monkeypatch.setenv("ENABLE_BACKEND_ACCESS_CONTROL", access_control)
    await run_graph_db_test("age")


async def test_delete_dataset_drops_its_age_graph(e2e_config, monkeypatch):
    from cognee.context_global_variables import backend_access_control_enabled
    from cognee.modules.data.methods import delete_dataset, get_datasets_by_name
    from cognee.modules.users.methods import get_default_user

    monkeypatch.setenv("ENABLE_BACKEND_ACCESS_CONTROL", "true")
    assert backend_access_control_enabled()

    dataset_name = "age_delete_me"
    await cognee.add(["Apache AGE drops the whole dataset graph on request."], dataset_name)
    await cognee.cognify([dataset_name])

    user = await get_default_user()
    dataset = (await get_datasets_by_name([dataset_name], user.id))[0]
    graph_name = f"cognee_{dataset.id.hex}"

    assert await support.graph_exists(graph_name)
    await delete_dataset(dataset)
    assert not await support.graph_exists(graph_name)
