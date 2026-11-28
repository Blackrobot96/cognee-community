"""Shared pytest setup: make the adapter package, packages/shared
(contract_suite) and tests/support.py importable from source (no install
required).

Test tiers (see packages/shared/contract_suite/README.md):
  - tests/unit/ — no network, no services, no secrets. Contract test plus
    mocked/pure-logic tests. Always run, no database needed.
  - tests/integration/ — per-method behavior against a live Apache AGE
    instance, gated by COGNEE_AGE_TESTS=1 (env: GRAPH_DATABASE_HOST/
    PORT/USERNAME/PASSWORD/DBNAME, defaults matching the package's
    docker-compose example). No LLM/embedding secrets.
  - tests/e2e/ — full add → cognify → search through cognee itself,
    gated by RUN_E2E_TESTS=1 plus a live server and the LLM/embedding
    backends the pipeline spends (the permissions test needs only an
    embedding backend, e.g. EMBEDDING_PROVIDER=fastembed).
"""

import pathlib
import sys

TESTS_DIR = pathlib.Path(__file__).parent
PACKAGE_ROOT = TESTS_DIR.parent

for path in (str(PACKAGE_ROOT), str(TESTS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)
if str(pathlib.Path(__file__).resolve().parents[3] / "shared") not in sys.path:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))

import pytest

import support


@pytest.fixture
def age_config(monkeypatch):
    """Point cognee's live graph config at the test AGE server (handler
    tests + e2e tier).

    cognee 1.6.1 loads GraphConfig from environment (pydantic-settings,
    field names GRAPH_DATABASE_*) and ``get_graph_config`` is lru_cached —
    set the env, clear the cache, yield the live config, clear again.
    """
    from cognee.infrastructure.databases.graph.config import get_graph_config

    for name, value in support.config_env().items():
        monkeypatch.setenv(name, value)
    get_graph_config.cache_clear()
    yield get_graph_config()
    get_graph_config.cache_clear()
