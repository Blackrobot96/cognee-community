"""Fixtures for the AGE integration tests (real Apache AGE, no
LLM/embedding secrets).

Every test module in this directory sets
``pytestmark = pytest.mark.skipif(not AGE_IT, ...)`` so the whole tier
skips unless COGNEE_AGE_TESTS=1. The shared ``age_config`` fixture lives
in tests/conftest.py (also used by the e2e tier).
"""

import pytest

import support
from cognee_community_graph_adapter_age import AgeAdapter, register


@pytest.fixture
async def adapter():
    """An AgeAdapter on the shared test graph, wiped in setup and
    teardown so reruns are deterministic and no other graph is touched."""
    register()
    inst = AgeAdapter(**support.adapter_kwargs())
    await inst.initialize()
    await inst.delete_graph()  # deterministic empty graph for every test
    yield inst
    await inst.delete_graph()
    await inst.close()
