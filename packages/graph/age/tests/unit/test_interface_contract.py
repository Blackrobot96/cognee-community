"""Interface-contract conformance tests (offline).

Validates ``AgeAdapter`` against the GraphDBInterface contract documented
in the cognee "Adding a New Graph Database" guide (and the interface at
topoteretes/cognee@ea065dff):

* ``add_nodes`` accepts the keyword-only ``replace: bool = False`` flag —
  entity consolidation and ``consolidate_entity_descriptions`` pass it and
  fail with ``TypeError`` on an adapter that does not. Our upsert always
  overwrites stored properties, so the flag is accepted and ignored.
* ``get_filtered_graph_data`` accepts the keyword-only
  ``include_edges: bool = True`` parameter; ``include_edges=False`` reads
  nodes only and performs no edge query.
* Registration lives in ``register.py`` (docs final-checklist step 2/4,
  same layout as the typedb/networkx siblings) and is idempotent.
* Upserts preserve learned properties (``feedback_weight`` on nodes and
  edges, ``truth_alignment`` / ``truth_epoch`` on nodes) when the
  incoming DataPoint carries the field defaults (``None``) — a
  re-ingestion must not erase what ``improve()`` learned. An explicit
  non-None incoming value is honored.
* Node write/read statements are chunked: no single statement carries
  more than ``_WRITE_CHUNK_SIZE`` nodes (a 10k-node cognify batch must
  not become one 10k-MERGE statement).

No database is required: the adapter's Cypher layer is faked per test.
"""

from __future__ import annotations

import importlib
import inspect
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cognee_community_graph_adapter_age"))

from cognee_community_graph_adapter_age import age_adapter  # noqa: E402
from cognee_community_graph_adapter_age.age_adapter import AgeAdapter  # noqa: E402

LEARNED_NODE_PROPS = ("feedback_weight", "truth_alignment", "truth_epoch")
LEARNED_EDGE_PROPS = ("feedback_weight",)


def _adapter() -> AgeAdapter:
    return AgeAdapter(
        graph_database_url="postgresql://age:5432/cognee",
        database_name="age_test",
    )


class _CypherRecorder:
    """Stands in for ``AgeAdapter._run_cypher``.

    ``existing`` maps node id -> stored properties; the phase-1 read
    statement (``WHERE n.id IN``) returns rows for the ids it mentions.
    Every statement executed is recorded for assertions.
    """

    def __init__(self, existing: dict[str, dict] | None = None):
        self.existing = existing or {}
        self.statements: list[str] = []

    @staticmethod
    def _vertex(props: dict) -> dict:
        # ``RETURN n`` yields vertex agtype text:
        # {"id": "<graphid>", "label": "Entity", "properties": {...}}
        return {
            "n": json.dumps(
                {"id": "2_1", "label": "Entity", "properties": props}
            )
        }

    async def __call__(self, cypher_text: str, columns: list[str] | None = None):
        self.statements.append(cypher_text)
        if "WHERE n.id IN" in cypher_text:
            return [
                self._vertex(props)
                for node_id, props in self.existing.items()
                if f'"{node_id}"' in cypher_text
            ]
        if "n.type IN" in cypher_text:
            # Attribute-filter read: the fake applies the filter server-
            # side — every stored node is an Entity.
            return [self._vertex(props) for props in self.existing.values()]
        return [{"r": None}]


# ----------------------------------------------------------------------
# Signatures
# ----------------------------------------------------------------------


def test_add_nodes_accepts_replace_keyword_only():
    params = inspect.signature(AgeAdapter.add_nodes).parameters
    assert "replace" in params, (
        "the docs' adapter contract requires add_nodes to accept the "
        "keyword-only `replace: bool = False` flag (entity consolidation "
        "and consolidate_entity_descriptions pass it)"
    )
    flag = params["replace"]
    assert flag.kind is inspect.Parameter.KEYWORD_ONLY
    assert flag.default is False


def test_get_filtered_graph_data_accepts_include_edges():
    params = inspect.signature(AgeAdapter.get_filtered_graph_data).parameters
    assert "include_edges" in params, (
        "GraphDBInterface.get_filtered_graph_data (cognee >= ea065dff) "
        "declares a keyword-only `include_edges: bool = True`"
    )
    flag = params["include_edges"]
    assert flag.kind is inspect.Parameter.KEYWORD_ONLY
    assert flag.default is True


# ----------------------------------------------------------------------
# Registration (docs final-checklist step 2/4: register.py)
# ----------------------------------------------------------------------


def test_register_module_registers_provider_and_handler():
    reg = importlib.import_module("cognee_community_graph_adapter_age.register")
    assert callable(reg.register)
    reg.register()  # idempotent — safe to call repeatedly

    from cognee.infrastructure.databases.graph.supported_databases import (
        supported_databases,
    )

    assert supported_databases["age"] is AgeAdapter

    from cognee.infrastructure.databases.dataset_database_handler.use_dataset_database_handler import (
        supported_dataset_database_handlers,
    )

    from cognee_community_graph_adapter_age.AgeDatasetDatabaseHandler import (
        AgeDatasetDatabaseHandler,
    )

    entry = supported_dataset_database_handlers["age_graph"]
    assert entry["handler_instance"] is AgeDatasetDatabaseHandler
    assert entry["handler_provider"] == "age"

    # The package re-exports the same callable (typedb sibling layout).
    from cognee_community_graph_adapter_age import register

    assert register is reg.register


# ----------------------------------------------------------------------
# Learned-property preservation on upsert
# ----------------------------------------------------------------------


async def test_node_upsert_preserves_learned_properties(monkeypatch):
    """Incoming field defaults (None) must not erase stored learned state."""
    stored = {
        "e1": {
            "id": "e1",
            "type": "Entity",
            "name": "Alice",
            "truth_alignment": [1.0, 0.5],
            "truth_epoch": 3,
            "feedback_weight": 0.9,
        }
    }
    recorder = _CypherRecorder(stored)
    adapter = _adapter()
    monkeypatch.setattr(adapter, "_run_cypher", recorder)

    # Mirrors a fresh Entity.model_dump(): learned fields present as None.
    incoming = {
        "id": "e1",
        "type": "Entity",
        "name": "Alice",
        "truth_alignment": None,
        "truth_epoch": None,
        "feedback_weight": None,
    }
    await adapter.add_nodes([incoming])

    updates = [
        s
        for s in recorder.statements
        if s.startswith("MATCH (n:Entity {id:") and " SET " in s
    ]
    assert len(updates) == 1, recorder.statements
    update = updates[0]
    for key in LEARNED_NODE_PROPS:
        assert f"n.{key}" not in update, (
            f"learned {key!r} was touched by an upsert carrying the field "
            f"default (None); stored value must be kept: {update}"
        )
    assert "n.name" in update, "ordinary properties must still be updated"


async def test_node_upsert_honors_explicit_learned_values(monkeypatch):
    """A non-None incoming value for a learned key is written."""
    stored = {"e1": {"id": "e1", "type": "Entity", "name": "Alice"}}
    recorder = _CypherRecorder(stored)
    adapter = _adapter()
    monkeypatch.setattr(adapter, "_run_cypher", recorder)

    incoming = {
        "id": "e1",
        "type": "Entity",
        "name": "Alice",
        "truth_alignment": [0.5, 0.5],
    }
    await adapter.add_nodes([incoming])

    updates = [
        s
        for s in recorder.statements
        if s.startswith("MATCH (n:Entity {id:") and " SET " in s
    ]
    assert len(updates) == 1
    assert "n.truth_alignment" in updates[0]


async def test_edge_upsert_preserves_learned_properties(monkeypatch):
    recorder = _CypherRecorder()
    adapter = _adapter()
    monkeypatch.setattr(adapter, "_run_cypher", recorder)

    await adapter.add_edges(
        [
            (
                "a",
                "b",
                "relatedTo",
                {"edge_text": "knows", "feedback_weight": None},
            )
        ]
    )

    upserts = [s for s in recorder.statements if "MERGE (a)-[" in s]
    assert len(upserts) == 1, recorder.statements
    upsert = upserts[0]
    assert "e.edge_text" in upsert
    for key in LEARNED_EDGE_PROPS:
        assert f"e.{key}" not in upsert, (
            f"learned edge property {key!r} was set to null from a field "
            f"default; stored value must be kept: {upsert}"
        )


# ----------------------------------------------------------------------
# Write batching (docs: slice payloads into _WRITE_CHUNK_SIZE)
# ----------------------------------------------------------------------


async def test_node_write_statements_are_chunked(monkeypatch):
    recorder = _CypherRecorder()
    adapter = _adapter()
    monkeypatch.setattr(adapter, "_run_cypher", recorder)

    total = 1200
    nodes = [
        {"id": f"node_{i:04d}", "type": "Entity", "name": f"node {i}"}
        for i in range(total)
    ]
    await adapter.add_nodes(nodes)

    chunk = age_adapter._WRITE_CHUNK_SIZE
    reads = [s for s in recorder.statements if "WHERE n.id IN" in s]
    creates = [s for s in recorder.statements if s.startswith("CREATE")]

    read_ids = sum(s.count('"node_') for s in reads)
    create_nodes = sum(s.count(":Entity") for s in creates)
    assert read_ids == total, "every node must be read back exactly once"
    assert create_nodes == total, "every node must be created exactly once"

    for stmt in reads:
        assert stmt.count('"node_') <= chunk, (
            f"existing-check statement carries more than {chunk} ids"
        )
    for stmt in creates:
        assert stmt.count(":Entity") <= chunk, (
            f"CREATE statement carries more than {chunk} nodes"
        )
    expected = math.ceil(total / chunk)
    assert len(reads) == expected
    assert len(creates) == expected


# ----------------------------------------------------------------------
# include_edges behavior
# ----------------------------------------------------------------------


async def test_get_filtered_graph_data_include_edges_false_skips_edges(
    monkeypatch,
):
    """``include_edges=False`` reads nodes only — no edge query at all."""
    stored = {
        "e1": {"id": "e1", "type": "Entity", "name": "Alice"},
        "e2": {"id": "e2", "type": "Entity", "name": "Bob"},
    }
    recorder = _CypherRecorder(stored)
    adapter = _adapter()
    monkeypatch.setattr(adapter, "_run_cypher", recorder)

    nodes, edges = await adapter.get_filtered_graph_data(
        [{"type": ["Entity"]}], include_edges=False
    )
    assert {n[0] for n in nodes} == {"e1", "e2"}
    assert edges == []
    # Exactly one statement: the node read. The edge query is skipped.
    assert len(recorder.statements) == 1, recorder.statements
