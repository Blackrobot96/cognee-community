"""Neighborhoods, nodesets, and filtered reads against a live Apache AGE
graph."""

import pytest

from support import AGE_IT, seed_people

pytestmark = pytest.mark.skipif(
    not AGE_IT, reason="live AGE tests disabled (set COGNEE_AGE_TESTS=1)"
)


class TestTraversal:
    async def _seed_chain(self, adapter):
        await adapter.add_nodes(
            [
                {"id": "a", "name": "A"},
                {"id": "b", "name": "B"},
                {"id": "c", "name": "C"},
                {"id": "d", "name": "D"},
            ]
        )
        await adapter.add_edges(
            [
                ("a", "b", "NEXT", {}),
                ("b", "c", "NEXT", {}),
                ("c", "d", "NEXT", {}),
            ]
        )

    async def test_get_neighborhood_depth_one(self, adapter):
        await self._seed_chain(adapter)
        nodes, edges = await adapter.get_neighborhood(["a"], depth=1)
        assert {node_id for node_id, _ in nodes} == {"a", "b"}
        assert {(s, t) for s, t, _, _ in edges} == {("a", "b")}

    async def test_get_neighborhood_depth_two(self, adapter):
        await self._seed_chain(adapter)
        nodes, _ = await adapter.get_neighborhood(["a"], depth=2)
        assert {node_id for node_id, _ in nodes} == {"a", "b", "c"}

    async def test_get_neighborhood_edge_type_filter(self, adapter):
        await adapter.add_nodes(
            [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}, {"id": "c", "name": "C"}]
        )
        await adapter.add_edges([("a", "b", "NEXT", {}), ("a", "c", "OTHER", {})])
        nodes, edges = await adapter.get_neighborhood(["a"], depth=2, edge_types=["NEXT"])
        assert {node_id for node_id, _ in nodes} == {"a", "b"}
        assert {(s, t, r) for s, t, r, _ in edges} == {("a", "b", "NEXT")}

    async def test_get_nodeset_subgraph_or_matches_by_name(self, adapter):
        # Primary: City nodes whose name is in the list. Subgraph: primary
        # nodes + their immediate neighbors + edges between included nodes.
        await adapter.add_nodes(
            [
                {"id": "paris", "name": "Paris", "type": "City"},
                {"id": "lyon", "name": "Lyon", "type": "City"},
                {"id": "france", "name": "France", "type": "Country"},
                {"id": "acme", "name": "ACME", "type": "Company"},
            ]
        )
        await adapter.add_edges(
            [
                ("paris", "france", "IN_COUNTRY", {}),
                ("lyon", "france", "IN_COUNTRY", {}),
                ("paris", "acme", "HOSTS", {}),
            ]
        )

        class City:
            pass

        nodes, edges = await adapter.get_nodeset_subgraph(City, ["Paris"], "OR")
        assert {node_id for node_id, _ in nodes} == {"paris", "france", "acme"}
        assert {(s, t, r) for s, t, r, _ in edges} == {
            ("paris", "france", "IN_COUNTRY"),
            ("paris", "acme", "HOSTS"),
        }

    async def test_get_nodeset_subgraph_and_matches_belongs_to_set(self, adapter):
        # AND: the node's belongs_to_set list must contain ALL requested names.
        await adapter.add_nodes(
            [
                {
                    "id": "t1",
                    "name": "Trip 1",
                    "type": "Trip",
                    "belongs_to_set": ["Paris", "Lyon"],
                },
                {
                    "id": "t2",
                    "name": "Trip 2",
                    "type": "Trip",
                    "belongs_to_set": ["Paris"],
                },
                {"id": "paris", "name": "Paris", "type": "City"},
                {"id": "lyon", "name": "Lyon", "type": "City"},
            ]
        )
        await adapter.add_edges(
            [
                ("t1", "paris", "VISITS", {}),
                ("t1", "lyon", "VISITS", {}),
                ("t2", "paris", "VISITS", {}),
            ]
        )

        class Trip:
            pass

        nodes, edges = await adapter.get_nodeset_subgraph(Trip, ["Paris", "Lyon"], "AND")
        # Only t1 satisfies AND; its neighbors are paris and lyon.
        assert {node_id for node_id, _ in nodes} == {"t1", "paris", "lyon"}
        assert {(s, t, r) for s, t, r, _ in edges} == {
            ("t1", "paris", "VISITS"),
            ("t1", "lyon", "VISITS"),
        }

    async def test_get_filtered_graph_data(self, adapter):
        await seed_people(adapter)
        await adapter.add_edges([("p3", "c1", "WORKS_FOR", {})])
        nodes, edges = await adapter.get_filtered_graph_data([{"type": ["Person"]}])
        assert {node_id for node_id, _ in nodes} == {"p1", "p2", "p3"}
        # only edges whose BOTH endpoints match survive
        assert {(s, t) for s, t, _, _ in edges} == {("p1", "p2"), ("p2", "p3")}
        assert not any("c1" in (s, t) for s, t, _, _ in edges)
