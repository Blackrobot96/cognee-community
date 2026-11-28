"""Offline tests for the AGE dataset database handler (access-control mode).

Under ``ENABLE_BACKEND_ACCESS_CONTROL`` each dataset maps to its own AGE
graph named ``cognee_<dataset uuid hex>`` (IMPL.md D6). The handler
(module ``AgeDatasetDatabaseHandler.py`` — PascalCase file, typedb
convention):

* ``create_dataset(dataset_id, user)`` -> connection-info dict for the
  DatasetDatabase row. Validates the configured graph provider is ``age``,
  requires ``dataset_id``, builds the graph name and bootstraps the graph
  through the module seam ``_bootstrap_graph(graph_name)`` (short-lived
  connection; so bad credentials fail at create time, not mid-cognify).
  Returns no plaintext credentials (interface contract).
* ``delete_dataset(dataset_database)`` -> validates the name matches
  ``cognee_[0-9a-f]{32}`` (never drop what we didn't create), evicts the
  graph engine cache entry **before** dropping the graph namespace through
  the module seam ``_drop_graph(graph_name)`` (``SELECT drop_graph(…, true)``).
  The adapter's ``delete_graph()`` only clears vertices — it is NOT used
  for namespace teardown.
* ``resolve_dataset_connection_info(dataset_database)`` -> fills live
  credentials from the graph config into ``graph_database_connection_info``
  (never persisted — interface contract).

All database access is faked: the handler module's ``_bootstrap_graph`` /
``_drop_graph`` / ``get_graph_config`` / ``graph_engine_cache`` references
are monkeypatched.
"""

import uuid
from types import SimpleNamespace
from typing import Any

import pytest

import cognee_community_graph_adapter_age.AgeDatasetDatabaseHandler as handler_module
from cognee_community_graph_adapter_age import register
from cognee_community_graph_adapter_age.AgeDatasetDatabaseHandler import (
    AgeDatasetDatabaseHandler,
)
from cognee.infrastructure.databases.dataset_database_handler import (
    supported_dataset_database_handlers,
)


class _FakeGraphConfig:
    def __init__(self, provider="age"):
        self.graph_database_provider = provider


class _EventRecorder:
    """Stands in for the _bootstrap_graph / _drop_graph module seams."""

    def __init__(self, events):
        self.events = events
        self.bootstrap_calls = []
        self.drop_calls = []
        self.config: Any = None  # set by the fakes fixture

    async def bootstrap(self, graph_name):
        self.bootstrap_calls.append(graph_name)
        self.events.append(("bootstrap", graph_name))

    async def drop(self, graph_name):
        self.drop_calls.append(graph_name)
        self.events.append(("drop", graph_name))


class _FakeGraphEngineCache:
    def __init__(self, events):
        self.events = events

    async def aevict_for_database(self, key):
        self.events.append(("evict", key))


@pytest.fixture
def fakes(monkeypatch):
    events = []
    recorder = _EventRecorder(events)
    config = _FakeGraphConfig()
    recorder.config = config
    monkeypatch.setattr(handler_module, "_bootstrap_graph", recorder.bootstrap)
    monkeypatch.setattr(handler_module, "_drop_graph", recorder.drop)
    monkeypatch.setattr(
        handler_module, "graph_engine_cache", _FakeGraphEngineCache(events)
    )
    monkeypatch.setattr(handler_module, "get_graph_config", lambda: config)
    return recorder, events


def _dataset_database_row(graph_name):
    """Minimal stand-in for a DatasetDatabase row."""
    return SimpleNamespace(
        dataset_id=None,
        graph_database_name=graph_name,
        graph_database_provider="age",
        graph_dataset_database_handler="age_graph",
        graph_database_key="",
        vector_database_name=None,
        vector_database_provider=None,
        vector_database_handler=None,
        vector_database_key=None,
    )


class TestCreateDataset:
    async def test_names_graph_by_dataset_uuid(self, fakes):
        dataset_id = uuid.uuid4()
        info = await AgeDatasetDatabaseHandler.create_dataset(dataset_id, None)
        assert info["graph_database_name"] == f"cognee_{dataset_id.hex}"

    async def test_bootstraps_graph_with_dataset_name(self, fakes):
        recorder, _ = fakes
        dataset_id = uuid.uuid4()
        await AgeDatasetDatabaseHandler.create_dataset(dataset_id, None)
        assert recorder.bootstrap_calls == [f"cognee_{dataset_id.hex}"]

    async def test_returns_provider_metadata(self, fakes):
        info = await AgeDatasetDatabaseHandler.create_dataset(uuid.uuid4(), None)
        assert info["graph_database_provider"] == "age"
        # DatasetDatabase's column is graph_dataset_database_handler —
        # get_or_create_dataset_database spreads this dict verbatim into
        # DatasetDatabase(**…), so extra/misspelled keys would crash the
        # row insert (verified against cognee 1.6.1's model).
        assert info["graph_dataset_database_handler"] == "age_graph"

    async def test_returns_no_plaintext_credentials(self, fakes):
        info = await AgeDatasetDatabaseHandler.create_dataset(uuid.uuid4(), None)
        assert "graph_database_password" not in info
        assert "graph_database_username" not in info

    async def test_rejects_missing_dataset_id(self, fakes):
        recorder, _ = fakes
        with pytest.raises(ValueError):
            await AgeDatasetDatabaseHandler.create_dataset(None, None)
        assert recorder.bootstrap_calls == []

    async def test_rejects_foreign_graph_provider(self, fakes, monkeypatch):
        recorder, _ = fakes
        monkeypatch.setattr(
            handler_module, "get_graph_config", lambda: _FakeGraphConfig("neo4j")
        )
        with pytest.raises(ValueError):
            await AgeDatasetDatabaseHandler.create_dataset(uuid.uuid4(), None)
        assert recorder.bootstrap_calls == []

    async def test_two_datasets_get_distinct_graphs(self, fakes):
        first = await AgeDatasetDatabaseHandler.create_dataset(uuid.uuid4(), None)
        second = await AgeDatasetDatabaseHandler.create_dataset(uuid.uuid4(), None)
        assert first["graph_database_name"] != second["graph_database_name"]


class TestDeleteDataset:
    async def test_evicts_cache_then_drops_graph(self, fakes):
        recorder, events = fakes
        name = "cognee_" + "ab" * 16
        await AgeDatasetDatabaseHandler.delete_dataset(_dataset_database_row(name))
        assert recorder.drop_calls == [name]
        assert events == [("evict", name), ("drop", name)]

    async def test_refuses_names_it_did_not_create(self, fakes):
        recorder, _ = fakes
        with pytest.raises(ValueError):
            await AgeDatasetDatabaseHandler.delete_dataset(
                _dataset_database_row("somebody_else_graph")
            )
        assert recorder.drop_calls == []

    async def test_refuses_missing_name(self, fakes):
        recorder, _ = fakes
        with pytest.raises(ValueError):
            await AgeDatasetDatabaseHandler.delete_dataset(
                _dataset_database_row(None)
            )
        assert recorder.drop_calls == []

    async def test_refuses_malformed_name(self, fakes):
        # right prefix, wrong suffix — still not ours
        recorder, _ = fakes
        with pytest.raises(ValueError):
            await AgeDatasetDatabaseHandler.delete_dataset(
                _dataset_database_row("cognee_xyz")
            )
        assert recorder.drop_calls == []


class TestDeleteDatasetRowShapes:
    """cognee 1.6.1 passes two row shapes to delete_dataset: the
    DatasetDatabase ORM object (modules/data/methods/delete_dataset.py)
    and a dict row mapping (prune_system.prune_graph_databases via
    get_all_data_from_table). Both must work."""

    async def test_accepts_dict_row_mapping_prune_shape(self, fakes):
        recorder, events = fakes
        name = "cognee_" + "cd" * 16
        row = {"graph_database_name": name, "graph_database_provider": "age"}
        await AgeDatasetDatabaseHandler.delete_dataset(row)
        assert recorder.drop_calls == [name]
        assert events == [("evict", name), ("drop", name)]

    async def test_refuses_foreign_name_via_dict_row(self, fakes):
        recorder, _ = fakes
        with pytest.raises(ValueError):
            await AgeDatasetDatabaseHandler.delete_dataset(
                {"graph_database_name": "cognee"}
            )
        assert recorder.drop_calls == []


class TestResolveConnectionInfo:
    async def test_injects_live_credentials_from_config(self, fakes, monkeypatch):
        recorder, events = fakes
        monkeypatch.setattr(recorder.config, "graph_database_username", "age-user", raising=False)
        monkeypatch.setattr(recorder.config, "graph_database_password", "age-pass", raising=False)
        row = _dataset_database_row("cognee_" + "0" * 32)
        row.graph_database_connection_info = {}
        result = await AgeDatasetDatabaseHandler.resolve_dataset_connection_info(row)
        # The interface returns the (mutated) row to the caller —
        # credentials live in the returned object, never persisted by us.
        assert result is row
        assert result.graph_database_connection_info["graph_database_username"] == "age-user"
        assert result.graph_database_connection_info["graph_database_password"] == "age-pass"

    async def test_survives_missing_connection_info(self, fakes, monkeypatch):
        recorder, events = fakes
        monkeypatch.setattr(recorder.config, "graph_database_username", "age-user", raising=False)
        monkeypatch.setattr(recorder.config, "graph_database_password", "age-pass", raising=False)
        row = _dataset_database_row("cognee_" + "0" * 32)
        # Rows predating the handler have no connection_info attribute at all.
        result = await AgeDatasetDatabaseHandler.resolve_dataset_connection_info(row)
        assert result.graph_database_connection_info["graph_database_username"] == "age-user"


class TestRegistration:
    def test_register_binds_age_graph_handler(self):
        # RED until M4 adds the use_dataset_database_handler line to register()
        register()
        entry = supported_dataset_database_handlers["age_graph"]
        assert entry["handler_instance"] is AgeDatasetDatabaseHandler
        assert entry["handler_provider"] == "age"
