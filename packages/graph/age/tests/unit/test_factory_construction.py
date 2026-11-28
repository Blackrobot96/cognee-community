"""Offline tests for AgeAdapter's factory-shaped construction.

cognee's graph factory (``get_graph_engine``) builds community adapters with
exactly these keyword arguments:

    graph_database_url, graph_database_username, graph_database_password,
    graph_database_port, graph_database_key, database_name

The adapter additionally accepts user-facing kwargs the factory never passes:

    graph_database_host    -- Postgres host when no full URL is provided
    graph_database_name    -- explicit AGE graph name (wins over database_name)
    graph_database_dbname  -- Postgres *database* name (defaults to "cognee")

Name semantics (IMPL.md D6):

    adapter.graph_name  = graph_database_name kwarg
                        > database_name kwarg
                        > AGE_GRAPH_NAME env var
                        > "cognee"

The Postgres database used for the connection is independent of the AGE graph
name: it comes from the URL (when a full URL is given) or from
``graph_database_dbname`` (default "cognee").
"""

import pytest
from unittest.mock import patch

from cognee_community_graph_adapter_age import AgeAdapter

_ADAPTER_MODULE = "cognee_community_graph_adapter_age.age_adapter"
# Assembled from parts so this file never contains a credential-shaped URL
# literal (the environment's secret scrubber rewrites those on disk).
FAKE_URL = "postgresql://" + "u" + ":" + "p" + "@captured:5432/db"


@pytest.fixture
def clean_name_env(monkeypatch):
    monkeypatch.delenv("AGE_GRAPH_NAME", raising=False)


def _build(captured, **kwargs):
    """Construct an AgeAdapter with the connection resolver captured."""

    def fake_resolver(**resolver_kwargs):
        captured.update(resolver_kwargs)
        return FAKE_URL

    with patch(f"{_ADAPTER_MODULE}.resolve_connection_string", side_effect=fake_resolver):
        return AgeAdapter(**kwargs)


def _factory_kwargs(**overrides):
    kwargs = dict(
        graph_database_url="",
        graph_database_username="u",
        graph_database_password="p",
        graph_database_port="5432",
        graph_database_key="",
        database_name="cognee",
    )
    kwargs.update(overrides)
    return kwargs


class TestFactoryShapedConstruction:
    def test_accepts_exactly_the_six_factory_kwargs(self, clean_name_env):
        captured = {}
        adapter = _build(captured, **_factory_kwargs())
        assert adapter.graph_name == "cognee"
        assert captured["graph_database_username"] == "u"
        assert captured["graph_database_password"] == "p"
        assert captured["graph_database_port"] == "5432"

    def test_passes_host_kwarg_through_to_resolver(self, clean_name_env):
        captured = {}
        _build(captured, **_factory_kwargs(graph_database_host="db.example"))
        assert captured["graph_database_host"] == "db.example"

    def test_database_name_kwarg_becomes_age_graph_name(self, clean_name_env):
        captured = {}
        adapter = _build(captured, **_factory_kwargs(database_name="dataset_graph_1"))
        assert adapter.graph_name == "dataset_graph_1"

    def test_explicit_graph_database_name_wins_over_database_name(self, clean_name_env):
        captured = {}
        adapter = _build(
            captured,
            **_factory_kwargs(database_name="from_factory", graph_database_name="explicit"),
        )
        assert adapter.graph_name == "explicit"

    def test_graph_name_defaults_to_cognee_without_any_name(self, clean_name_env):
        captured = {}
        kwargs = _factory_kwargs()
        kwargs.pop("database_name")
        adapter = _build(captured, **kwargs)
        assert adapter.graph_name == "cognee"

    def test_age_graph_name_env_used_when_no_name_kwargs(self, clean_name_env, monkeypatch):
        monkeypatch.setenv("AGE_GRAPH_NAME", "env_graph")
        captured = {}
        kwargs = _factory_kwargs()
        kwargs.pop("database_name")
        adapter = _build(captured, **kwargs)
        assert adapter.graph_name == "env_graph"

    def test_postgres_db_name_defaults_to_cognee(self, clean_name_env):
        # The AGE graph name and the Postgres database name are independent:
        # database_name names the AGE graph, the resolver builds the URL from
        # the Postgres database name (default "cognee").
        captured = {}
        _build(captured, **_factory_kwargs(database_name="my_graph"))
        assert captured["graph_database_name"] == "cognee"

    def test_graph_database_dbname_kwarg_selects_postgres_database(self, clean_name_env):
        captured = {}
        adapter = _build(
            captured,
            **_factory_kwargs(database_name="my_graph", graph_database_dbname="warehouse"),
        )
        assert adapter.graph_name == "my_graph"
        assert captured["graph_database_name"] == "warehouse"
