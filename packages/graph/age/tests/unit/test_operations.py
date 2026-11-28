"""Unit tests for the M3 pure operations layer (offline, no DB).

The Cypher builders and normalizers are pure functions: their exact
output is asserted here (escaping, identifier rules, alias parsing),
while the adapter methods that run them against a pool are covered by
the live suite (tests/test_age.py) and the pool-fake lifecycle tests.
"""

import datetime
import decimal
import uuid

import pytest

from cognee_community_graph_adapter_age import operations
from cognee.infrastructure.engine import DataPoint


class TestNormalizeNode:
    def test_dict_input(self):
        node_id, props = operations.normalize_node({"id": "n1", "name": "Alice"})
        assert node_id == "n1"
        assert props == {"id": "n1", "name": "Alice"}

    def test_dict_without_id_raises(self):
        with pytest.raises(ValueError):
            operations.normalize_node({"name": "Alice"})

    def test_dict_with_none_id_raises(self):
        with pytest.raises(ValueError):
            operations.normalize_node({"id": None, "name": "Alice"})

    def test_str_input(self):
        node_id, props = operations.normalize_node("plain-id")
        assert node_id == "plain-id"
        assert props == {"id": "plain-id"}

    def test_id_props_tuple_input(self):
        # GraphDBInterface's Node alias: (node_id, properties)
        node_id, props = operations.normalize_node(("n1", {"name": "Alice"}))
        assert node_id == "n1"
        assert props == {"id": "n1", "name": "Alice"}

    def test_tuple_id_wins_over_props_id(self):
        node_id, props = operations.normalize_node(("t1", {"id": "stale", "name": "A"}))
        assert node_id == "t1"
        assert props["id"] == "t1"

    def test_tuple_with_empty_id_raises(self):
        with pytest.raises(ValueError):
            operations.normalize_node(("", {"name": "Alice"}))

    def test_data_point_input(self):
        class Person(DataPoint):
            name: str

        person = Person(id=uuid.UUID(int=1), name="Alice")
        node_id, props = operations.normalize_node(person)
        assert node_id == str(uuid.UUID(int=1))
        assert props["name"] == "Alice"
        assert props["id"] == node_id
        # DataPoint's own type field is kept (label semantics)
        assert props["type"] == "Person"

    def test_uuid_property_sanitized_to_str(self):
        u = uuid.UUID(int=42)
        _, props = operations.normalize_node({"id": "n1", "owner": u})
        assert props["owner"] == str(u)

    def test_datetime_property_sanitized_to_isoformat(self):
        dt = datetime.datetime(2026, 11, 28, 12, 0, 0)
        _, props = operations.normalize_node({"id": "n1", "when": dt})
        assert props["when"] == "2026-11-28T12:00:00"

    def test_decimal_property_sanitized_to_float(self):
        _, props = operations.normalize_node(
            {"id": "n1", "amount": decimal.Decimal("1.5")}
        )
        assert props["amount"] == 1.5

    def test_nested_structures_sanitized_recursively(self):
        u = uuid.UUID(int=7)
        _, props = operations.normalize_node(
            {"id": "n1", "meta": {"owner": u, "tags": [u, "x"]}}
        )
        assert props["meta"] == {"owner": str(u), "tags": [str(u), "x"]}


class TestNormalizeEdge:
    def test_tuple_input(self):
        s, t, r, props = operations.normalize_edge(("p1", "p2", "KNOWS", {"since": 2020}))
        assert (s, t, r) == ("p1", "p2", "KNOWS")
        assert props == {"since": 2020}

    def test_tuple_with_none_props(self):
        s, t, r, props = operations.normalize_edge(("p1", "p2", "KNOWS", None))
        assert props == {}

    def test_dict_input(self):
        s, t, r, props = operations.normalize_edge(
            {
                "source_node_id": "p1",
                "target_node_id": "p2",
                "type": "KNOWS",
                "since": 2020,
            }
        )
        assert (s, t, r) == ("p1", "p2", "KNOWS")
        assert props == {"since": 2020}

    def test_dict_relationship_name_alias(self):
        s, t, r, props = operations.normalize_edge(
            {"source_node_id": "p1", "target_node_id": "p2", "relationship_name": "R"}
        )
        assert r == "R"
        assert props == {}

    def test_missing_target_raises(self):
        with pytest.raises(ValueError):
            operations.normalize_edge({"source_node_id": "p1", "type": "R"})

    def test_wrong_tuple_arity_raises(self):
        with pytest.raises(ValueError):
            operations.normalize_edge(("p1", "p2"))

    def test_unsupported_type_raises(self):
        with pytest.raises(TypeError):
            operations.normalize_edge(42)


class TestParseCypherReturnAliases:
    def test_single_aliased(self):
        assert operations.parse_cypher_return_aliases("MATCH (n) RETURN count(n) AS c") == [
            "c"
        ]

    def test_multiple_aliased(self):
        (
            got,
        ) = [
            operations.parse_cypher_return_aliases(
                "MATCH (n) RETURN n.id AS id, n.name AS nm, count(n) AS c"
            )
        ]
        assert got == ["id", "nm", "c"]

    def test_bare_identifiers_become_aliases(self):
        assert operations.parse_cypher_return_aliases("MATCH (a), (b) RETURN a, b") == [
            "a",
            "b",
        ]

    def test_unaliased_expression_gets_generated_name(self):
        assert operations.parse_cypher_return_aliases("MATCH (n) RETURN count(n)") == [
            "r1"
        ]

    def test_mixed_aliases(self):
        (
            got,
        ) = [
            operations.parse_cypher_return_aliases(
                "MATCH (n) RETURN n, count(n) AS c, coalesce(n.a, n.b)"
            )
        ]
        assert got == ["n", "c", "r3"]

    def test_case_insensitive(self):
        assert operations.parse_cypher_return_aliases("match (n) return n.id as i") == [
            "i"
        ]

    def test_return_inside_string_ignored(self):
        (
            got,
        ) = [
            operations.parse_cypher_return_aliases(
                "MATCH (n) WHERE n.x = 'RETURN y' RETURN n.id AS i"
            )
        ]
        assert got == ["i"]

    def test_trailing_semicolon_and_whitespace(self):
        assert operations.parse_cypher_return_aliases("  MATCH (n) RETURN n.id AS i ;  ") == [
            "i"
        ]

    def test_commas_inside_function_args_do_not_split(self):
        (
            got,
        ) = [
            operations.parse_cypher_return_aliases(
                "MATCH (n) RETURN coalesce(n.a, n.b) AS x, 1 AS y"
            )
        ]
        assert got == ["x", "y"]

    def test_no_return_raises(self):
        with pytest.raises(ValueError):
            operations.parse_cypher_return_aliases("MATCH (n) CREATE (n)")


class TestInlineCypherParams:
    def test_simple_string(self):
        got = operations.inline_cypher_params(
            "MATCH (n) WHERE n.id = $id RETURN n", {"id": "p1"}
        )
        assert got == 'MATCH (n) WHERE n.id = "p1" RETURN n'

    def test_string_with_quotes_is_json_escaped(self):
        got = operations.inline_cypher_params(
            "MATCH (n) WHERE n.x = $v", {"v": 'a"b'}
        )
        assert got == 'MATCH (n) WHERE n.x = "a\\"b"'

    def test_non_string_types(self):
        got = operations.inline_cypher_params(
            "MATCH (n) WHERE n.a = $a AND n.b = $b AND n.c = $c AND n.d = $d",
            {"a": 1, "b": 2.5, "c": True, "d": ["x", "y"]},
        )
        assert got == (
            "MATCH (n) WHERE n.a = 1 AND n.b = 2.5 AND n.c = true "
            'AND n.d = ["x","y"]'
        )

    def test_unknown_param_raises(self):
        with pytest.raises(ValueError):
            operations.inline_cypher_params("MATCH (n) WHERE n.id = $missing", {})

    def test_param_inside_string_literal_is_untouched(self):
        got = operations.inline_cypher_params(
            "MATCH (n) WHERE n.x = '$id' AND n.id = $id", {"id": "p1"}
        )
        assert got == 'MATCH (n) WHERE n.x = \'$id\' AND n.id = "p1"'

    def test_duplicate_param_occurrences(self):
        got = operations.inline_cypher_params(
            "MATCH (n) WHERE n.id = $id AND m.id = $id", {"id": "p1"}
        )
        assert got.count('"p1"') == 2

    def test_unused_params_are_ok(self):
        got = operations.inline_cypher_params("MATCH (n) RETURN n", {"id": "p1", "x": 1})
        assert got == "MATCH (n) RETURN n"


class TestNodeBuilders:
    def test_create_single(self):
        got = operations.node_create_cypher([("n1", {"id": "n1", "name": "Alice"})])
        assert got == 'CREATE (n0:Entity {id: "n1", name: "Alice"})'

    def test_create_multiple_comma_joined(self):
        got = operations.node_create_cypher(
            [
                ("b1", {"id": "b1", "name": "B1"}),
                ("b2", {"id": "b2", "name": "B2"}),
            ]
        )
        assert got == (
            'CREATE (n0:Entity {id: "b1", name: "B1"}), '
            '(n1:Entity {id: "b2", name: "B2"})'
        )

    def test_create_escapes_string_values(self):
        got = operations.node_create_cypher(
            [("n1", {"id": "n1", "name": 'O"Brien'})]
        )
        assert got == 'CREATE (n0:Entity {id: "n1", name: "O\\"Brien"})'

    def test_create_rejects_non_identifier_keys(self):
        with pytest.raises(ValueError):
            operations.node_create_cypher([("n1", {"id": "n1", "1": 1})])

    def test_create_empty_raises(self):
        with pytest.raises(ValueError):
            operations.node_create_cypher([])

    def test_update_sets_each_key(self):
        got = operations.node_update_cypher("n1", {"name": "Bob", "age": 31})
        assert got == 'MATCH (n:Entity {id: "n1"}) SET n.name = "Bob", n.age = 31'

    def test_update_empty_props_is_noop_match(self):
        got = operations.node_update_cypher("n1", {})
        assert got == 'MATCH (n:Entity {id: "n1"})'

    def test_existing_ids_query(self):
        got = operations.nodes_existing_cypher(["a", "b"])
        assert got == 'MATCH (n:Entity) WHERE n.id IN ["a","b"] RETURN n'

    def test_delete_query(self):
        got = operations.nodes_delete_cypher(["a", "b"])
        assert got == 'MATCH (n:Entity) WHERE n.id IN ["a","b"] DETACH DELETE n'


class TestEdgeBuilders:
    def test_upsert_without_props(self):
        got = operations.edge_upsert_cypher("p1", "p2", "KNOWS", {})
        assert got == (
            'MATCH (a:Entity {id: "p1"}), (b:Entity {id: "p2"}) '
            "MERGE (a)-[e:EDGE {s: \"p1\", t: \"p2\", r: \"KNOWS\"}]->(b)"
        )

    def test_upsert_with_props(self):
        got = operations.edge_upsert_cypher("p1", "p2", "KNOWS", {"since": 2020})
        assert got.endswith("SET e.since = 2020")

    def test_upsert_rejects_non_identifier_keys(self):
        with pytest.raises(ValueError):
            operations.edge_upsert_cypher("p1", "p2", "KNOWS", {"k v": 1})


class TestReadBuilders:
    def test_get_node(self):
        assert operations.get_node_cypher("n1") == 'MATCH (n:Entity {id: "n1"}) RETURN n'

    def test_get_nodes(self):
        assert operations.get_nodes_cypher(["a", "b"]) == (
            'MATCH (n:Entity) WHERE n.id IN ["a","b"] RETURN n'
        )

    def test_get_edges(self):
        assert operations.get_edges_cypher("p1") == (
            'MATCH (n:Entity {id: "p1"})-[e:EDGE]-(m:Entity) RETURN e'
        )

    def test_get_neighbors(self):
        assert operations.get_neighbors_cypher("p1") == (
            'MATCH (n:Entity {id: "p1"})-[e:EDGE]-(m:Entity) RETURN m'
        )

    def test_get_connections(self):
        assert operations.get_connections_cypher("p1") == (
            'MATCH (n:Entity {id: "p1"})-[e:EDGE]-(m:Entity) RETURN n, e, m'
        )

    def test_graph_nodes_and_edges(self):
        assert operations.graph_nodes_cypher() == "MATCH (n:Entity) RETURN n"
        assert operations.graph_edges_cypher() == (
            "MATCH (a:Entity)-[e:EDGE]->(b:Entity) RETURN e"
        )

    def test_counts(self):
        assert operations.count_nodes_cypher() == "MATCH (n:Entity) RETURN count(n) AS c"
        assert operations.count_edges_cypher() == (
            "MATCH ()-[e:EDGE]->() RETURN count(e) AS c"
        )

    def test_delete_all(self):
        assert operations.delete_all_cypher() == "MATCH (n:Entity) DETACH DELETE n"


class TestCypherValueLiteral:
    """AGE 1.8 inline value rendering (probed 2026-11-28, Z1–Z6)."""

    def test_scalars(self):
        cvl = operations.cypher_value_literal
        assert cvl(None) == "null"
        assert cvl(True) == "true"
        assert cvl(False) == "false"
        assert cvl(7) == "7"
        assert cvl(2.5) == "2.5"
        assert cvl("plain") == '"plain"'
        assert cvl('a"b') == '"a\\"b"'
        assert cvl(decimal.Decimal("1.50")) == "1.50"

    def test_list_is_compact(self):
        assert operations.cypher_value_literal(["x", 1, None]) == '["x",1,null]'

    def test_nested_dict_uses_bare_keys(self):
        # Z3: {index_fields: []} accepted; {"index_fields": []} rejected
        assert (
            operations.cypher_value_literal({"k": 1, "s": "v"}) == '{k:1,s:"v"}'
        )
        assert (
            operations.cypher_value_literal({"index_fields": []})
            == "{index_fields:[]}"
        )

    def test_nested_dict_non_identifier_key_raises(self):
        with pytest.raises(ValueError, match="not a bare Cypher identifier"):
            operations.cypher_value_literal({"a.b": 1})
        with pytest.raises(ValueError):
            operations.cypher_value_literal({"m": {"x y": 1}})

    def test_non_finite_float_raises(self):
        with pytest.raises(ValueError, match="non-finite"):
            operations.cypher_value_literal(float("inf"))
        with pytest.raises(ValueError):
            operations.cypher_value_literal(float("nan"))

    def test_unrepresentable_type_raises(self):
        with pytest.raises(ValueError, match="unrepresentable"):
            operations.cypher_value_literal(object())


class TestNestedValueWritePaths:
    """D8 gate: nested maps with non-identifier keys route to SQL."""

    def test_needs_sql_path_flat_ok(self):
        assert operations.needs_sql_path({"id": "n1", "name": "A"}) is False

    def test_needs_sql_path_top_level_non_identifier(self):
        assert operations.needs_sql_path({"a.b": 1}) is True

    def test_needs_sql_path_nested_bare_ok(self):
        assert operations.needs_sql_path({"m": {"index_fields": []}}) is False

    def test_needs_sql_path_nested_non_identifier(self):
        assert operations.needs_sql_path({"m": {"index_fields.x": []}}) is True
        assert operations.needs_sql_path({"lst": [{"a b": 1}]}) is True

    def test_needs_sql_path_non_finite_float(self):
        assert operations.needs_sql_path({"f": float("inf")}) is True
        assert operations.needs_sql_path({"f": 1.5}) is False

    def test_create_with_data_point_metadata_shape(self):
        # DataPoint.model_dump() always carries metadata={"index_fields": []}
        got = operations.node_create_cypher(
            [("n1", {"id": "n1", "metadata": {"index_fields": []}})]
        )
        assert got == 'CREATE (n0:Entity {id: "n1", metadata: {index_fields:[]}})'

    def test_update_with_nested_dict(self):
        got = operations.node_update_cypher("n1", {"m": {"k": 1}})
        assert got == 'MATCH (n:Entity {id: "n1"}) SET n.m = {k:1}'

    def test_edge_upsert_with_nested_dict(self):
        got = operations.edge_upsert_cypher("a", "b", "R", {"m": {"k": 1}})
        assert got.endswith(" SET e.m = {k:1}")

    def test_param_with_dict_value_inlines_bare_keys(self):
        got = operations.inline_cypher_params(
            "MATCH (n) WHERE n.meta = $m RETURN n", {"m": {"k": 1}}
        )
        assert got == "MATCH (n) WHERE n.meta = {k:1} RETURN n"

    def test_param_with_non_identifier_key_raises(self):
        with pytest.raises(ValueError):
            operations.inline_cypher_params(
                "MATCH (n) WHERE n.meta = $m RETURN n", {"m": {"a.b": 1}}
            )
