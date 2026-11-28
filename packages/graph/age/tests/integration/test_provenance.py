"""source_ref stamping round-trips through the live graph.

cognee's add/cognify always forwards ``source_ref_key`` /
``pipeline_run_id`` on bulk writes; the adapter stores the key in a
``_source_ref_keys`` list property (nodes AND edges), unioned on
updates. These tests pin that contract against a real Apache AGE.
"""

import pytest

from support import AGE_IT

pytestmark = pytest.mark.skipif(
    not AGE_IT, reason="live AGE tests disabled (set COGNEE_AGE_TESTS=1)"
)


class TestSourceRefStamping:
    async def test_node_carries_source_ref_key(self, adapter):
        await adapter.add_nodes(
            [{"id": "n1", "name": "Alice"}],
            source_ref_key="ds:data",
            pipeline_run_id="run-1",
        )
        got = await adapter.get_node("n1")
        assert got["_source_ref_keys"] == ["ds:data"]

    async def test_node_without_source_ref_key_untagged(self, adapter):
        await adapter.add_nodes([{"id": "n1", "name": "Alice"}])
        got = await adapter.get_node("n1")
        assert "_source_ref_keys" not in got

    async def test_edge_carries_source_ref_key(self, adapter):
        await adapter.add_nodes([{"id": "n1", "name": "A"}, {"id": "n2", "name": "B"}])
        await adapter.add_edges(
            [("n1", "n2", "LINKS", {})],
            source_ref_key="ds:data",
            pipeline_run_id="run-1",
        )
        _, edges = await adapter.get_graph_data()
        props = [
            props
            for s, t, r, props in edges
            if (s, t, r) == ("n1", "n2", "LINKS")
        ][0]
        assert props["_source_ref_keys"] == ["ds:data"]

    async def test_keys_accumulate_and_dedupe_across_updates(self, adapter):
        await adapter.add_nodes([{"id": "n1", "name": "A"}], source_ref_key="k1")
        await adapter.add_nodes([{"id": "n1", "name": "A"}], source_ref_key="k2")
        await adapter.add_nodes([{"id": "n1", "name": "A"}], source_ref_key="k1")
        got = await adapter.get_node("n1")
        assert got["_source_ref_keys"] == ["k1", "k2"]

    async def test_dict_source_ref_key_round_trips(self, adapter):
        # dict keys (per-node overrides) are legal per the interface
        key = {"dataset_id": "d1", "data_id": "x1"}
        await adapter.add_nodes([{"id": "n1", "name": "A"}], source_ref_key=key)
        got = await adapter.get_node("n1")
        assert got["_source_ref_keys"] == [key]
