"""Edge writes and existence checks against a live Apache AGE graph."""

import pytest

from support import AGE_IT, seed_people

pytestmark = pytest.mark.skipif(
    not AGE_IT, reason="live AGE tests disabled (set COGNEE_AGE_TESTS=1)"
)


class TestEdgeWrites:
    async def test_add_edge_and_get_edges(self, adapter):
        await seed_people(adapter)
        edges = await adapter.get_edges("p1")
        assert ("p1", "p2", "KNOWS") in {(s, t, r) for s, t, r, _ in edges}
        assert ("p1", "pr1", "WORKS_ON") in {(s, t, r) for s, t, r, _ in edges}

    async def test_add_edges_skips_edges_with_missing_endpoints(self, adapter):
        await seed_people(adapter)
        await adapter.add_edges([("p1", "ghost", "KNOWS", {})])
        assert await adapter.has_edge("p1", "ghost", "KNOWS") is False
        nodes, _ = await adapter.get_graph_data()
        assert "ghost" not in {node_id for node_id, _ in nodes}

    async def test_add_edge_is_idempotent(self, adapter):
        await seed_people(adapter)
        await adapter.add_edges([("p1", "p2", "KNOWS", {"since": 2020})])
        _, edges = await adapter.get_graph_data()
        count = sum(1 for s, t, r, _ in edges if (s, t, r) == ("p1", "p2", "KNOWS"))
        assert count == 1

    async def test_add_edges_accepts_source_ref_kwargs(self, adapter):
        await seed_people(adapter)
        await adapter.add_edges(
            [("p1", "c1", "WORKS_FOR", {})],
            source_ref_key="dataset:data",
            pipeline_run_id="run-1",
        )
        assert await adapter.has_edge("p1", "c1", "WORKS_FOR") is True


class TestEdgeChecks:
    async def test_has_edge_directional(self, adapter):
        await seed_people(adapter)
        assert await adapter.has_edge("p1", "p2", "KNOWS") is True
        assert await adapter.has_edge("p2", "p1", "KNOWS") is False

    async def test_has_edge_wrong_relationship_name_is_false(self, adapter):
        await seed_people(adapter)
        assert await adapter.has_edge("p1", "p2", "WORKS_ON") is False

    async def test_has_edges_returns_only_existing_edges(self, adapter):
        await seed_people(adapter)
        existing = ("p1", "p2", "KNOWS", {})
        missing = ("p1", "p3", "KNOWS", {})
        got = await adapter.has_edges([existing, missing])
        assert {(s, t, r) for s, t, r, _ in got} == {("p1", "p2", "KNOWS")}
