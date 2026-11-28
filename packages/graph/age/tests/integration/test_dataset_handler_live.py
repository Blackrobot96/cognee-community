"""Per-dataset database handler against a REAL Apache AGE cluster.

Live edition of tests/unit/test_dataset_handler.py: exercises the
short-lived connection seams (``_bootstrap_graph`` / ``_drop_graph`` /
``_dsn``) end to end — provisioning, isolation, and cascade teardown.
No LLM/embedding secrets needed.
"""

import uuid
from types import SimpleNamespace

import pytest
from cognee.infrastructure.databases.graph.config import get_graph_config

from cognee_community_graph_adapter_age import AgeAdapter
from cognee_community_graph_adapter_age.AgeDatasetDatabaseHandler import (
    AGE_DATASET_DATABASE_HANDLER,
    AgeDatasetDatabaseHandler,
)

import support
from support import AGE_IT, graph_exists

pytestmark = pytest.mark.skipif(
    not AGE_IT, reason="live AGE tests disabled (set COGNEE_AGE_TESTS=1)"
)

PASSWORD_KEY = "graph_database_" + "password"


def _row(info: dict) -> SimpleNamespace:
    """A row mapping, the shape cognee's prune path hands delete_dataset
    (a read-only mapping, not necessarily the ORM object)."""
    return SimpleNamespace(**info)


async def _cleanup(info: dict) -> None:
    await AgeDatasetDatabaseHandler.delete_dataset(_row(info))


class TestCreateDataset:
    async def test_returns_row_columns_only(self, age_config):
        dataset_id = uuid.uuid4()
        info = await AgeDatasetDatabaseHandler.create_dataset(dataset_id, None)
        try:
            assert info["graph_database_provider"] == "age"
            assert info["graph_dataset_database_handler"] == AGE_DATASET_DATABASE_HANDLER
            assert info["graph_database_name"] == f"cognee_{dataset_id.hex}"
            assert info["graph_database_url"] == ""  # never a URL with secrets
            conn_info = info["graph_database_connection_info"]
            assert conn_info["graph_database_host"] == support.env(
                "GRAPH_DATABASE_HOST", support.POD_HOST
            )
            assert str(conn_info["graph_database_port"]) == support.env(
                "GRAPH_DATABASE_PORT", support.POD_PORT
            )
            # credentials are attached at resolve time, never persisted
            assert PASSWORD_KEY not in conn_info
            assert "graph_database_username" not in conn_info
        finally:
            await _cleanup(info)

    async def test_provisions_a_usable_graph(self, age_config):
        dataset_id = uuid.uuid4()
        info = await AgeDatasetDatabaseHandler.create_dataset(dataset_id, None)
        name = info["graph_database_name"]
        try:
            assert await graph_exists(name) is True
            # the adapter can use the provisioned graph immediately
            kwargs = support.adapter_kwargs()
            kwargs["database_name"] = name
            adapter = AgeAdapter(**kwargs)
            try:
                await adapter.initialize()
                assert await adapter.is_empty() is True
                await adapter.add_node({"id": "n1", "name": "tenant data"})
                got = await adapter.get_node("n1")
                assert got is not None and got["name"] == "tenant data"
            finally:
                await adapter.close()
        finally:
            await _cleanup(info)

    async def test_is_idempotent_for_the_same_dataset(self, age_config):
        dataset_id = uuid.uuid4()
        first = await AgeDatasetDatabaseHandler.create_dataset(dataset_id, None)
        second = await AgeDatasetDatabaseHandler.create_dataset(dataset_id, None)
        try:
            assert first["graph_database_name"] == second["graph_database_name"]
            assert await graph_exists(first["graph_database_name"]) is True
        finally:
            await _cleanup(first)

    async def test_requires_age_provider(self, age_config, monkeypatch):
        monkeypatch.setenv("GRAPH_DATABASE_PROVIDER", "networkx")
        get_graph_config.cache_clear()
        try:
            with pytest.raises(ValueError, match="GRAPH_DATABASE_PROVIDER=age"):
                await AgeDatasetDatabaseHandler.create_dataset(uuid.uuid4(), None)
        finally:
            get_graph_config.cache_clear()

    async def test_requires_dataset_id(self, age_config):
        with pytest.raises(ValueError, match="dataset_id"):
            await AgeDatasetDatabaseHandler.create_dataset(None, None)


class TestDatasetIsolation:
    async def test_datasets_are_isolated(self, age_config):
        first = await AgeDatasetDatabaseHandler.create_dataset(uuid.uuid4(), None)
        second = await AgeDatasetDatabaseHandler.create_dataset(uuid.uuid4(), None)
        try:
            kwargs_a = support.adapter_kwargs()
            kwargs_a["database_name"] = first["graph_database_name"]
            kwargs_b = support.adapter_kwargs()
            kwargs_b["database_name"] = second["graph_database_name"]
            adapter_a = AgeAdapter(**kwargs_a)
            adapter_b = AgeAdapter(**kwargs_b)
            try:
                await adapter_a.initialize()
                await adapter_b.initialize()
                await adapter_a.add_node({"id": "shared-id", "name": "only in A"})
                assert await adapter_a.get_node("shared-id") is not None
                assert await adapter_b.get_node("shared-id") is None
                assert await adapter_b.is_empty() is True
            finally:
                await adapter_a.close()
                await adapter_b.close()
        finally:
            await _cleanup(first)
            await _cleanup(second)


class TestDeleteDataset:
    async def test_drops_a_non_empty_graph(self, age_config):
        info = await AgeDatasetDatabaseHandler.create_dataset(uuid.uuid4(), None)
        name = info["graph_database_name"]
        kwargs = support.adapter_kwargs()
        kwargs["database_name"] = name
        adapter = AgeAdapter(**kwargs)
        try:
            await adapter.initialize()
            await adapter.add_node({"id": "n1", "name": "data before the drop"})
            assert await adapter.is_empty() is False
            await adapter.close()
            await AgeDatasetDatabaseHandler.delete_dataset(_row(info))
            assert await graph_exists(name) is False
        finally:
            await adapter.close()

    @pytest.mark.parametrize(
        "foreign_name",
        [
            "cognee",  # the Postgres database, not a handler-owned graph
            "age_test",  # the shared test graph
            "cognee_123",  # not 32 hex
            "other_" + "a" * 32,  # wrong prefix
            "cognee_" + "g" * 32,  # not hex
            "",
            None,
        ],
    )
    async def test_refuses_foreign_graph_names(self, age_config, foreign_name):
        with pytest.raises(ValueError, match="Refusing to drop"):
            await AgeDatasetDatabaseHandler.delete_dataset(
                _row({"graph_database_name": foreign_name})
            )

    async def test_foreign_graph_survives_refused_delete(self, age_config):
        foreign = support.test_graph_name()  # age_test
        from cognee_community_graph_adapter_age.AgeDatasetDatabaseHandler import (
            _bootstrap_graph,
            _drop_graph,
        )

        await _bootstrap_graph(foreign)
        try:
            with pytest.raises(ValueError):
                await AgeDatasetDatabaseHandler.delete_dataset(
                    _row({"graph_database_name": foreign})
                )
            assert await graph_exists(foreign) is True  # still here
        finally:
            await _drop_graph(foreign)


class TestResolveConnectionInfo:
    async def test_injects_live_credentials_into_the_row(self, age_config):
        info = await AgeDatasetDatabaseHandler.create_dataset(uuid.uuid4(), None)
        try:
            row = _row(info)
            resolved = await AgeDatasetDatabaseHandler.resolve_dataset_connection_info(row)
            assert resolved is row  # mutates + returns, per the interface
            conn_info = resolved.graph_database_connection_info
            assert conn_info["graph_database_username"] == support.env(
                "GRAPH_DATABASE_USERNAME", support.POD_USER
            )
            assert conn_info[PASSWORD_KEY] == support.env(
                "GRAPH_DATABASE_PASSWORD", support.POD_PASSWORD
            )
            # non-secret connection info survives resolution
            assert conn_info["graph_database_host"] == support.env(
                "GRAPH_DATABASE_HOST", support.POD_HOST
            )
        finally:
            await _cleanup(info)

    async def test_handles_a_row_without_connection_info(self, age_config):
        # a row mapping that never carried connection info still resolves
        row = SimpleNamespace(graph_database_name="cognee_" + uuid.uuid4().hex)
        resolved = await AgeDatasetDatabaseHandler.resolve_dataset_connection_info(row)
        assert resolved is row
        assert (
            resolved.graph_database_connection_info["graph_database_username"]
            == support.env("GRAPH_DATABASE_USERNAME", support.POD_USER)
        )
