"""Node reads/writes/deletes against a live Apache AGE graph."""

import uuid

import pytest
from cognee.infrastructure.engine import DataPoint

from support import AGE_IT, seed_people

pytestmark = pytest.mark.skipif(
    not AGE_IT, reason="live AGE tests disabled (set COGNEE_AGE_TESTS=1)"
)


class TestBootstrap:
    async def test_is_empty_on_fresh_graph(self, adapter):
        assert await adapter.is_empty() is True

    async def test_get_graph_data_on_empty_graph(self, adapter):
        assert await adapter.get_graph_data() == ([], [])


class TestNodeWrites:
    async def test_add_node_and_get_node(self, adapter):
        await adapter.add_node({"id": "n1", "name": "Alice"})
        got = await adapter.get_node("n1")
        assert got is not None
        assert got["id"] == "n1"
        assert got["name"] == "Alice"

    async def test_add_node_accepts_data_point(self, adapter):
        class Person(DataPoint):
            name: str

        person = Person(id=uuid.uuid4(), name="Alice")
        await adapter.add_node(person)
        got = await adapter.get_node(str(person.id))
        assert got is not None
        assert got["name"] == "Alice"

    async def test_get_missing_node_returns_none(self, adapter):
        assert await adapter.get_node("nope") is None

    async def test_add_nodes_and_get_nodes(self, adapter):
        await seed_people(adapter)
        got = await adapter.get_nodes(["p1", "p2", "p3", "pr1", "c1"])
        assert {node["id"] for node in got} == {"p1", "p2", "p3", "pr1", "c1"}

    async def test_get_nodes_for_missing_ids_returns_empty_list(self, adapter):
        assert await adapter.get_nodes(["nope"]) == []

    async def test_add_nodes_is_idempotent_last_write_wins(self, adapter):
        await adapter.add_nodes([{"id": "n1", "name": "Alice", "version": 1}])
        await adapter.add_nodes([{"id": "n1", "name": "Alice", "version": 2}])
        got = await adapter.get_node("n1")
        assert got["version"] == 2
        nodes, _ = await adapter.get_graph_data()
        assert [node_id for node_id, _ in nodes if node_id == "n1"] == ["n1"]

    async def test_add_nodes_accepts_source_ref_kwargs(self, adapter):
        # get_graph_engine always forwards these kwargs on bulk writes.
        await adapter.add_nodes(
            [{"id": "n1", "name": "Alice"}],
            source_ref_key="dataset:data",
            pipeline_run_id="run-1",
        )
        got = await adapter.get_node("n1")
        assert got is not None


class TestNodeDeletes:
    async def test_delete_node_removes_node(self, adapter):
        await seed_people(adapter)
        await adapter.delete_node("p2")
        assert await adapter.get_node("p2") is None
        nodes, _ = await adapter.get_graph_data()
        assert "p2" not in {node_id for node_id, _ in nodes}

    async def test_delete_nodes_removes_all(self, adapter):
        await seed_people(adapter)
        await adapter.delete_nodes(["p1", "p2", "p3"])
        assert await adapter.get_nodes(["p1", "p2", "p3"]) == []

    async def test_delete_missing_node_is_tolerated(self, adapter):
        await adapter.delete_node("nope")  # must not raise
