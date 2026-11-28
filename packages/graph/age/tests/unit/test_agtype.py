"""Offline tests for agtype value parsing and literal construction.

AGE returns cypher() results as *text* in agtype form (JSON plus optional
``::vertex`` / ``::edge`` type suffixes). The adapter needs:

* ``agtype_to_python(raw)`` -- scalar/map/list agtype text -> Python value
* ``parse_node(raw)``       -- vertex text -> its ``properties`` dict
* ``parse_edge(raw)``       -- edge text -> its ``properties`` dict
* ``to_agtype_literal(v)``  -- Python value -> agtype text literal safe to
  inline into a cypher() statement (AGE cypher() does not support parameter
  binding for map values, so values are inlined as literals)
"""

import pytest

from cognee_community_graph_adapter_age.agtype import (
    agtype_to_python,
    parse_edge,
    parse_node,
    to_agtype_literal,
)

VERTEX = (
    '{"id": 844, "label": "Entity", "properties": '
    '{"id": "a", "name": "Alice", "age": 30, "tags": ["x", "y"], "meta": {"k": "v"}}}'
)
EDGE = (
    '{"id": 1, "label": "KNOWS", "start_id": 844, "end_id": 845, '
    '"properties": {"r": "knows", "w": 0.5}}'
)


class TestAgtypeToPython:
    def test_string(self):
        assert agtype_to_python('"Alice2"') == "Alice2"

    def test_int(self):
        assert agtype_to_python("42") == 42

    def test_float(self):
        assert agtype_to_python("1.5") == 1.5

    def test_bool(self):
        assert agtype_to_python("true") is True
        assert agtype_to_python("false") is False

    def test_null(self):
        assert agtype_to_python("null") is None

    def test_list(self):
        assert agtype_to_python('["x", 1, true]') == ["x", 1, True]

    def test_nested_map(self):
        assert agtype_to_python('{"a": {"b": [1, 2]}, "c": "d"}') == {
            "a": {"b": [1, 2]},
            "c": "d",
        }

    def test_unicode(self):
        assert agtype_to_python('"ÄÖÜ"') == "ÄÖÜ"

    def test_none_input_returns_none(self):
        assert agtype_to_python(None) is None


class TestAgtypeToPythonInfNan:
    """agtype is a JSON superset: infinities/nan can arrive as bare
    tokens (IMPL.md risk table) — the parser must be tolerant of them."""

    def test_inf(self):
        import math

        assert agtype_to_python("inf") == math.inf

    def test_neg_inf(self):
        import math

        assert agtype_to_python("-inf") == -math.inf

    def test_nan(self):
        import math

        assert math.isnan(agtype_to_python("nan"))

    def test_inf_nan_inside_map(self):
        import math

        out = agtype_to_python('{"a": inf, "b": [nan], "c": -inf}')
        assert out["a"] == math.inf
        assert math.isnan(out["b"][0])
        assert out["c"] == -math.inf


class TestParseNode:
    def test_returns_properties_with_vertex_suffix(self):
        assert parse_node(VERTEX + "::vertex") == {
            "id": "a",
            "name": "Alice",
            "age": 30,
            "tags": ["x", "y"],
            "meta": {"k": "v"},
        }

    def test_returns_properties_without_suffix(self):
        assert parse_node(VERTEX) == parse_node(VERTEX + "::vertex")

    def test_empty_properties(self):
        assert parse_node('{"id": 1, "label": "Entity", "properties": {}}::vertex') == {}

    def test_missing_properties_key_yields_empty_dict(self):
        assert parse_node('{"id": 1, "label": "Entity"}::vertex') == {}


class TestParseEdge:
    def test_returns_properties_with_edge_suffix(self):
        assert parse_edge(EDGE + "::edge") == {"r": "knows", "w": 0.5}

    def test_returns_properties_without_suffix(self):
        assert parse_edge(EDGE) == {"r": "knows", "w": 0.5}

    def test_empty_properties(self):
        raw = '{"id": 1, "label": "R", "start_id": 1, "end_id": 2, "properties": {}}'
        assert parse_edge(raw + "::edge") == {}


class TestToAgtypeLiteral:
    def test_string_is_json_quoted(self):
        out = to_agtype_literal("Alice")
        assert out.startswith('"') and out.endswith('"')
        import json

        assert json.loads(out) == "Alice"

    def test_single_quote_survives_roundtrip(self):
        import json

        assert json.loads(to_agtype_literal("O'Brien")) == "O'Brien"

    def test_unicode_not_ascii_escaped(self):
        import json

        out = to_agtype_literal("ÄÖÜ")
        assert json.loads(out) == "ÄÖÜ"
        assert "ÄÖÜ" in out

    def test_int(self):
        assert to_agtype_literal(42) == "42"

    def test_float(self):
        assert to_agtype_literal(1.5) == "1.5"

    def test_bool_uses_json_spelling(self):
        assert to_agtype_literal(True) == "true"
        assert to_agtype_literal(False) == "false"

    def test_none_becomes_null(self):
        assert to_agtype_literal(None) == "null"

    def test_map(self):
        import json

        out = to_agtype_literal({"a": 1, "b": ["x"]})
        assert json.loads(out) == {"a": 1, "b": ["x"]}

    def test_nested_structure(self):
        import json

        value = {"tags": ["x", "y"], "meta": {"k": "v"}, "score": 0.5}
        assert json.loads(to_agtype_literal(value)) == value

    def test_unserializable_raises_type_error(self):
        with pytest.raises(TypeError):
            to_agtype_literal(object())

    def test_set_is_not_serializable(self):
        with pytest.raises(TypeError):
            to_agtype_literal({"a", "b"})


class TestAgtypeToPythonNumeric:
    """``::numeric`` suffix — AGE emits it for user-cast numeric values
    (``to_numeric()``); the official driver parses them to Decimal.
    Precision must survive (float64 cannot hold these)."""

    def test_numeric_int(self):
        from decimal import Decimal

        out = agtype_to_python("12345678901234567890123456789123456789::numeric")
        assert out == Decimal("12345678901234567890123456789123456789")

    def test_numeric_float(self):
        from decimal import Decimal

        out = agtype_to_python("12345678901234567890123456789123456789.789::numeric")
        assert out == Decimal("12345678901234567890123456789123456789.789")

    def test_numeric_exponent(self):
        from decimal import Decimal

        out = agtype_to_python("6.45161290322581e+46::numeric")
        assert out == Decimal("6.45161290322581e+46")

    def test_numeric_in_map(self):
        from decimal import Decimal

        out = agtype_to_python(
            '{"big": 12345678901234567890123456789123456789::numeric, "yn": true}'
        )
        assert out == {
            "big": Decimal("12345678901234567890123456789123456789"),
            "yn": True,
        }

    def test_numeric_in_list(self):
        from decimal import Decimal

        assert agtype_to_python("[1, 2.5::numeric]") == [1, Decimal("2.5")]

    def test_numeric_garbage_raises(self):
        with pytest.raises(ValueError):
            agtype_to_python("abc::numeric")

    def test_map_with_numeric_suffix_raises(self):
        with pytest.raises(ValueError):
            agtype_to_python('{"a": 1}::numeric')

    def test_string_containing_numeric_suffix_unaffected(self):
        assert agtype_to_python('"5::numeric"') == "5::numeric"


class TestAgtypeToPythonPath:
    """``::path`` suffix — a list of vertex/edge agtype objects. Only the
    per-element type suffixes are non-JSON, so elements are split at top
    level (string-context aware) and each element parsed normally."""

    PATH = (
        '[{"id": 1, "label": "A", "properties": {"name": "start"}}::vertex, '
        '{"id": 10, "label": "r1", "end_id": 2, "start_id": 1, '
        '"properties": {"w": 1}}::edge, '
        '{"id": 2, "label": "B", "properties": {"name": "end"}}::vertex]::path'
    )

    def test_path_elements(self):
        out = agtype_to_python(self.PATH)
        assert isinstance(out, list)
        assert out[0] == {"id": 1, "label": "A", "properties": {"name": "start"}}
        assert out[1] == {
            "id": 10,
            "label": "r1",
            "end_id": 2,
            "start_id": 1,
            "properties": {"w": 1},
        }
        assert out[2] == {"id": 2, "label": "B", "properties": {"name": "end"}}

    def test_path_single_element(self):
        out = agtype_to_python('[{"id": 7, "label": "X", "properties": {}}::vertex]::path')
        assert out == [{"id": 7, "label": "X", "properties": {}}]

    def test_path_empty(self):
        assert agtype_to_python("[]::path") == []

    def test_path_braces_in_string_value(self):
        # a string value containing suffix text must not confuse the split
        raw = (
            '[{"id": 1, "label": "A", '
            '"properties": {"note": "x}::vertex y"}}::vertex]::path'
        )
        out = agtype_to_python(raw)
        assert out[0]["properties"]["note"] == "x}::vertex y"

    def test_path_garbage_raises(self):
        with pytest.raises(ValueError):
            agtype_to_python("[oops]::path")
