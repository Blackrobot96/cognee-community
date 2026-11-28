# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
#
# Adapted from the Apache AGE Python driver test suite
# (apache/age, drivers/python/test_agtypes.py, master, fetched
# 2026-11-28) to validate cognee_community_graph_adapter_age.agtype.
#
# Where the ported expectation differs from the reference driver's
# behavior, the difference is deliberate and documented in the test:
#
# * String escapes: the reference driver keeps JSON escape sequences as
#   literal backslashes (issue #2418 "fix"); this adapter decodes them,
#   which is the correct round-trip for values AGE re-serialized from
#   JSON.
# * Malformed / truncated / empty input: the reference driver recovers
#   silently to None via ANTLR error recovery; this adapter raises
#   ValueError — a silent None would mask server-side bugs in a graph
#   adapter.
"""Ported agtype cases from the Apache AGE driver suite (Apache-2.0)."""

import json
import math
from decimal import Decimal

import pytest

from cognee_community_graph_adapter_age.agtype import (
    agtype_to_python,
    parse_edge,
    parse_node,
)


def parse(text):
    return agtype_to_python(text)


def props_of(value):
    return value["properties"]


class TestScalar:
    """Ported from TestAgtype.test_scalar (fixtures verbatim)."""

    def test_map_with_numeric(self):
        map_str = (
            '{"name": "Smith", "num":123, "yn":true, '
            '"bigInt":123456789123456789123456789123456789::numeric}'
        )
        assert parse(map_str) == {
            "name": "Smith",
            "num": 123,
            "yn": True,
            "bigInt": Decimal("123456789123456789123456789123456789"),
        }

    def test_array_with_numeric(self):
        arr_str = (
            '["name", "Smith", "num", 123, "yn", true, '
            "123456789123456789123456789123456789.8888::numeric]"
        )
        assert parse(arr_str) == [
            "name",
            "Smith",
            "num",
            123,
            "yn",
            True,
            Decimal("123456789123456789123456789123456789.8888"),
        ]

    def test_string(self):
        assert parse('"abcd"') == "abcd"

    def test_int(self):
        assert parse("1234") == 1234

    def test_float(self):
        assert parse("1234.56789") == 1234.56789

    def test_float_exponent(self):
        assert parse("6.45161290322581e+46") == 6.45161290322581e+46

    def test_numeric_float(self):
        assert parse("12345678901234567890123456789123456789.789::numeric") == Decimal(
            "12345678901234567890123456789123456789.789"
        )

    def test_numeric_int(self):
        assert parse("12345678901234567890123456789123456789::numeric") == Decimal(
            "12345678901234567890123456789123456789"
        )

    def test_bool(self):
        assert parse("true") is True

    def test_nan_word(self):
        assert math.isnan(parse("NaN"))

    def test_positive_infinity_word(self):
        assert math.isinf(parse("Infinity"))

    def test_negative_infinity_word(self):
        assert math.isinf(parse("-Infinity"))

    def test_none_input(self):
        # The reference driver parses None to None; this adapter matches.
        assert parse(None) is None


class TestVertex:
    """Ported from TestAgtype.test_vertex (fixture verbatim)."""

    VERTEX_EXP = (
        '{"id": 2251799813685425, "label": "Person", '
        '"properties": {"name": "Smith", "numInt":123, "numFloat": 384.23424, '
        '"bigInt":123456789123456789123456789123456789123456789123456789123456789123456789123456789123456789123456789123456789::numeric, '
        '"bigFloat":123456789123456789123456789123456789.12345::numeric, '
        '"yn":true, "nullVal": null}}::vertex'
    )

    def test_vertex_fields(self):
        vertex = parse(self.VERTEX_EXP)
        assert vertex["id"] == 2251799813685425
        assert vertex["label"] == "Person"
        assert props_of(vertex)["name"] == "Smith"
        assert props_of(vertex)["numInt"] == 123
        assert props_of(vertex)["numFloat"] == 384.23424
        assert props_of(vertex)["bigInt"] == Decimal(
            "123456789123456789123456789123456789123456789123456789123456789123456789123456789123456789123456789123456789"
        )
        assert props_of(vertex)["bigFloat"] == Decimal(
            "123456789123456789123456789123456789.12345"
        )
        assert props_of(vertex)["yn"] is True
        assert props_of(vertex)["nullVal"] is None

    def test_parse_node_exposes_properties(self):
        assert parse_node(self.VERTEX_EXP)["name"] == "Smith"


class TestPath:
    """Ported from TestAgtype.test_path (fixture verbatim)."""

    PATH_EXP = (
        '[{"id": 2251799813685425, "label": "Person", "properties": {"name": "Smith"}}::vertex, '
        '{"id": 2533274790396576, "label": "workWith", "end_id": 2251799813685425, '
        '"start_id": 2251799813685424, '
        '"properties": {"weight": 3, "bigFloat":123456789123456789123456789.12345::numeric}}::edge, '
        '{"id": 2251799813685424, "label": "Person", "properties": {"name": "Joe"}}::vertex]::path'
    )

    def test_path_elements(self):
        path = parse(self.PATH_EXP)
        assert isinstance(path, list)
        assert len(path) == 3
        assert path[0]["id"] == 2251799813685425
        assert path[0]["label"] == "Person"
        assert props_of(path[0])["name"] == "Smith"
        assert path[1]["id"] == 2533274790396576
        assert path[1]["label"] == "workWith"
        assert props_of(path[1])["weight"] == 3
        assert props_of(path[1])["bigFloat"] == Decimal(
            "123456789123456789123456789.12345"
        )
        assert path[2]["id"] == 2251799813685424
        assert path[2]["label"] == "Person"
        assert props_of(path[2])["name"] == "Joe"


class TestVertexShapes:
    """Ported from the issue-#2367 suites (fixtures verbatim)."""

    def test_large_array_properties(self):
        vertex_exp = (
            '{"id": 1125899906842625, "label": "TestNode", '
            '"properties": {"name": "test", '
            '"tags": ["tag1", "tag2", "tag3", "tag4", "tag5", "tag6", "tag7", '
            '"tag8", "tag9", "tag10", "tag11", "tag12"]}}::vertex'
        )
        vertex = parse(vertex_exp)
        assert vertex["id"] == 1125899906842625
        assert vertex["label"] == "TestNode"
        assert props_of(vertex)["name"] == "test"
        assert len(props_of(vertex)["tags"]) == 12
        assert props_of(vertex)["tags"][0] == "tag1"
        assert props_of(vertex)["tags"][11] == "tag12"

    def test_special_characters_in_properties(self):
        # DELIBERATE DIFFERENCE from the reference driver: their visitor
        # keeps JSON escapes as literal backslashes (issue #2418); this
        # adapter decodes them, which is the correct round-trip for
        # values AGE re-serialized from JSON.
        logical_description = 'Quoted "text", path C:\\tmp\\file, line1\nline2, café 雪'
        props = json.dumps(
            {"name": "test", "description": logical_description},
            ensure_ascii=False,
        )
        vertex_exp = (
            '{"id": 1125899906842626, "label": "TestNode", '
            '"properties": ' + props + "}::vertex"
        )
        vertex = parse(vertex_exp)
        assert vertex["id"] == 1125899906842626
        assert props_of(vertex)["name"] == "test"
        assert props_of(vertex)["description"] == logical_description

    def test_nested_properties(self):
        vertex_exp = (
            '{"id": 1125899906842627, "label": "TestNode", '
            '"properties": {"name": "test", '
            '"metadata": {"level1": {"level2": {"level3": "deep_value"}}}}}::vertex'
        )
        vertex = parse(vertex_exp)
        assert vertex["id"] == 1125899906842627
        assert props_of(vertex)["name"] == "test"
        assert (
            props_of(vertex)["metadata"]["level1"]["level2"]["level3"]
            == "deep_value"
        )

    def test_empty_properties(self):
        vertex_exp = '{"id": 1125899906842628, "label": "EmptyNode", "properties": {}}::vertex'
        vertex = parse(vertex_exp)
        assert vertex["id"] == 1125899906842628
        assert vertex["label"] == "EmptyNode"
        assert vertex["properties"] == {}

    def test_null_property_values(self):
        vertex_exp = (
            '{"id": 1125899906842629, "label": "TestNode", '
            '"properties": {"name": "test", "optional": null, "also_null": null}}::vertex'
        )
        vertex = parse(vertex_exp)
        assert props_of(vertex)["name"] == "test"
        assert props_of(vertex)["optional"] is None
        assert props_of(vertex)["also_null"] is None


class TestEdgeShapes:
    """Ported from the issue-#2367 suites (fixtures verbatim)."""

    def test_edge_with_complex_properties(self):
        edge_exp = (
            '{"id": 2533274790396577, "label": "HAS_RELATION", '
            '"end_id": 1125899906842625, "start_id": 1125899906842626, '
            '"properties": {"weight": 3, "tags": ["a", "b", "c"], "active": true}}::edge'
        )
        edge = parse(edge_exp)
        assert edge["id"] == 2533274790396577
        assert edge["label"] == "HAS_RELATION"
        assert edge["start_id"] == 1125899906842626
        assert edge["end_id"] == 1125899906842625
        assert props_of(edge)["weight"] == 3
        assert props_of(edge)["tags"] == ["a", "b", "c"]
        assert props_of(edge)["active"] is True
        assert parse_edge(edge_exp)["weight"] == 3

    def test_path_with_multiple_edges(self):
        path_exp = (
            '[{"id": 1, "label": "A", "properties": {"name": "start"}}::vertex, '
            '{"id": 10, "label": "r1", "end_id": 2, "start_id": 1, "properties": {"w": 1}}::edge, '
            '{"id": 2, "label": "B", "properties": {"name": "middle"}}::vertex, '
            '{"id": 11, "label": "r2", "end_id": 3, "start_id": 2, "properties": {"w": 2}}::edge, '
            '{"id": 3, "label": "C", "properties": {"name": "end"}}::vertex]::path'
        )
        path = parse(path_exp)
        assert len(path) == 5
        assert props_of(path[0])["name"] == "start"
        assert props_of(path[2])["name"] == "middle"
        assert props_of(path[4])["name"] == "end"


class TestInputEdgeCases:
    """Ported from test_empty_input / test_array_of_mixed_types."""

    def test_array_of_mixed_types(self):
        arr_str = '["str", 42, true, null, [1, 2, 3], {"key": "val"}]'
        result = parse(arr_str)
        assert result[0] == "str"
        assert result[1] == 42
        assert result[2] is True
        assert result[3] is None
        assert result[4] == [1, 2, 3]
        assert result[5] == {"key": "val"}

    def test_empty_string_raises(self):
        # DELIBERATE DIFFERENCE: the reference driver returns None for
        # empty input (silent error recovery); this adapter fails
        # explicitly instead of masking a server-side bug.
        with pytest.raises(ValueError):
            parse("")


class TestStringEscapes:
    """Ported from test_string_value_preserves_inner_quotes (issue #2418,
    fixtures verbatim).

    DELIBERATE DIFFERENCE: the reference driver keeps the escape
    backslashes (their "fix" for #2418 preserves them); this adapter
    decodes the JSON escapes, which is the correct round-trip — the
    value AGE serialized WAS the decoded string.
    """

    def test_inner_quotes(self):
        assert parse('"foo \\"bar\\""') == 'foo "bar"'

    def test_leading_escaped_quote(self):
        assert parse('"\\"leading"') == '"leading'

    def test_trailing_escaped_quote(self):
        assert parse('"trailing\\""') == 'trailing"'

    def test_empty_string(self):
        assert parse('""') == ""

    def test_escaped_quote_in_key(self):
        assert parse('{"key\\"q": 1}') == {'key"q': 1}


class TestMalformedInput:
    """Ported from test_malformed_vertex_raises_agtypeerror_or_recovers
    (issue #2367, fixtures verbatim).

    DELIBERATE DIFFERENCE: the reference driver either raises
    AGTypeError or recovers silently to None; this adapter always
    raises ValueError — never AttributeError, never silent None.
    """

    MALFORMED_INPUTS = [
        '{"id": 1, "label":}::vertex',
        '{"id": 1, "label": "X", "properties": {}::vertex',
        "{::vertex",
        '{"id": 1, "label": "X", "properties": {"key":}}::vertex',
    ]

    @pytest.mark.parametrize("malformed", MALFORMED_INPUTS)
    def test_malformed_raises_value_error(self, malformed):
        with pytest.raises(ValueError):
            parse(malformed)


class TestTruncatedInput:
    """Ported from test_truncated_agtype_does_not_crash (issue #2367,
    fixtures verbatim).

    DELIBERATE DIFFERENCE: the reference driver recovers truncated
    input to None; this adapter raises ValueError explicitly.
    """

    TRUNCATED_INPUTS = [
        '{"id": 1, "label": "X", "properties": {"name": "te',
        '{"id": 1, "label": "X"',
        '[{"id": 1}::vertex, {"id": 2',
    ]

    @pytest.mark.parametrize("truncated", TRUNCATED_INPUTS)
    def test_truncated_raises_value_error(self, truncated):
        with pytest.raises(ValueError):
            parse(truncated)
