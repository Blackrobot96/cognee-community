"""Whole-graph reads, raw Cypher, and teardown against a live Apache AGE
graph."""

import pytest

from support import AGE_IT, seed_people

pytestmark = pytest.mark.skipif(
    not AGE_IT, reason="live AGE tests disabled (set COGNEE_AGE_TESTS=1)"
)


class TestReads:
    async def test_get_graph_data_roundtrip(self, adapter):
        await seed_people(adapter)
        nodes, edges = await adapter.get_graph_data()
        assert {node_id for node_id, _ in nodes} == {"p1", "p2", "p3", "pr1", "c1"}
        by_id = {node_id: props for node_id, props in nodes}
        assert by_id["p1"]["name"] == "Alice"
        assert by_id["p1"]["age"] == 30
        assert {(s, t, r) for s, t, r, _ in edges} == {
            ("p1", "p2", "KNOWS"),
            ("p2", "p3", "KNOWS"),
            ("p1", "pr1", "WORKS_ON"),
        }
        knows = [props for s, t, r, props in edges if (s, t, r) == ("p1", "p2", "KNOWS")][0]
        assert knows["since"] == 2020

    async def test_get_graph_metrics_reports_real_counts(self, adapter):
        # 5 nodes / 3 edges: a-b-c chain plus a detached... no: p1-p2-p3 chain
        # and p1-pr1 -> one component of 4 (p1, p2, p3, pr1) and one isolated
        # (c1). 2*3 / 5 = 1.2 mean degree; density 3 / (5*4) = 0.15.
        await seed_people(adapter)
        metrics = await adapter.get_graph_metrics(include_optional=True)
        assert metrics["num_nodes"] == 5
        assert metrics["num_edges"] == 3
        assert metrics["mean_degree"] == pytest.approx(6 / 5)
        assert metrics["edge_density"] == pytest.approx(3 / 20)
        assert metrics["num_connected_components"] == 2
        assert sorted(metrics["sizes_of_connected_components"]) == [1, 4]
        assert metrics["num_selfloops"] == 0

    async def test_get_neighbors_returns_neighbor_properties(self, adapter):
        await seed_people(adapter)
        neighbors = await adapter.get_neighbors("p1")
        assert {node["id"] for node in neighbors} == {"p2", "pr1"}

    async def test_get_neighbors_of_isolated_node_is_empty(self, adapter):
        await seed_people(adapter)
        assert await adapter.get_neighbors("c1") == []

    async def test_get_connections_includes_relationship_name(self, adapter):
        await seed_people(adapter)
        connections = await adapter.get_connections("p2")
        assert len(connections) == 2
        for own, rel, connected in connections:
            assert own["id"] == "p2"
            assert connected["id"] in {"p1", "p3"}
            assert rel["relationship_name"] == "KNOWS"
        # edge properties flow through alongside the relationship name
        assert any(rel.get("since") in (2020, 2021) for _, rel, _ in connections)


class TestQueryAndTeardown:
    async def test_query_returns_rows_keyed_by_return_aliases(self, adapter):
        await seed_people(adapter)
        rows = await adapter.query("MATCH (n) RETURN count(n) AS c", {})
        assert rows == [{"c": 5}]

    async def test_delete_graph_clears_everything(self, adapter):
        await seed_people(adapter)
        assert await adapter.is_empty() is False
        await adapter.delete_graph()
        assert await adapter.is_empty() is True
        assert await adapter.get_graph_data() == ([], [])

    async def test_adapter_is_usable_after_delete_graph(self, adapter):
        await seed_people(adapter)
        await adapter.delete_graph()
        await adapter.add_node({"id": "n1", "name": "Alice"})
        got = await adapter.get_node("n1")
        assert got is not None
        assert got["name"] == "Alice"
