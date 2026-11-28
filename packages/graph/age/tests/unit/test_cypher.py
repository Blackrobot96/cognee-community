"""Offline tests for the cypher() SQL wrapper.

AGE exposes openCypher through the ``cypher(graph_name, $tag$...$tag$)``
SQL table function, which returns one ``agtype`` column per RETURN column:

    SELECT * FROM cypher('cognee', $<hex>$MATCH (n) RETURN n$<hex>$) AS (n agtype)

The wrapper must:

* ``validate_graph_name(name)`` -- reject anything that is not a safe SQL
  identifier (the graph name is inlined into the SQL text)
* ``sql_quote(s)``              -- single-quote a SQL string literal
  (embedded single quotes doubled)
* ``make_cypher_sql(graph, cypher_text, columns)`` -- build the full
  statement, embedding the cypher body *verbatim* between a hex ``$tag$``
  that cannot collide with any ``$...$`` sequence in the body
"""

import re

import pytest

from cognee_community_graph_adapter_age.cypher import (
    make_cypher_sql,
    sql_quote,
    validate_graph_name,
)


class TestValidateGraphName:
    @pytest.mark.parametrize(
        "name", ["cognee", "a", "_g", "graph_2", "A1_b", "cognee_abc123"]
    )
    def test_accepts_identifiers(self, name):
        assert validate_graph_name(name) == name

    @pytest.mark.parametrize(
        "name",
        [
            "",
            "my graph",
            "g;drop",
            "a'b",
            'a"b',
            "9abc",
            "a.b",
            "a-b",
            "über",
            "$x$",
        ],
    )
    def test_rejects_unsafe_names(self, name):
        with pytest.raises(ValueError):
            validate_graph_name(name)


class TestSqlQuote:
    def test_plain(self):
        assert sql_quote("abc") == "'abc'"

    def test_single_quote_is_doubled(self):
        assert sql_quote("o'reilly") == "'o''reilly'"

    def test_empty_string(self):
        assert sql_quote("") == "''"

    def test_only_quotes(self):
        assert sql_quote("''") == "''''''"

    def test_unicode_passthrough(self):
        assert sql_quote("münchen") == "'münchen'"


class TestMakeCypherSql:
    def test_exact_statement_form(self):
        sql = make_cypher_sql("cognee", "MATCH (n) RETURN n", ["n"])
        match = re.fullmatch(
            r"SELECT \* FROM cypher\('cognee', \$(?P<tag>[0-9a-f]{8,16})\$"
            r"MATCH \(n\) RETURN n\$(?P=tag)\$\) AS \(n agtype\)",
            sql,
        )
        assert match, f"unexpected statement: {sql}"

    def test_tag_is_hex_and_stable_per_call_shape(self):
        sql = make_cypher_sql("cognee", "RETURN 1 AS a", ["a"])
        tag = re.search(r"cypher\('cognee', \$(?P<tag>[0-9a-f]+)\$", sql)
        assert tag
        int(tag.group("tag"), 16)  # raises if not hex

    def test_tag_is_valid_dollar_quote_identifier(self):
        # A tag starting with a digit makes Postgres parse ``$1...`` as a
        # positional parameter (verified live against AGE 1.8.0).
        sql = make_cypher_sql("cognee", "RETURN 1 AS a", ["a"])
        tag = re.search(r"cypher\('cognee', \$(?P<tag>[0-9a-f]+)\$", sql).group("tag")
        assert re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", tag)

    def test_multiple_columns(self):
        sql = make_cypher_sql("cognee", "RETURN 1 AS a, 2 AS b", ["a", "b", "c"])
        assert sql.endswith("AS (a agtype, b agtype, c agtype)")

    def test_empty_column_list(self):
        sql = make_cypher_sql("cognee", "RETURN 1", [])
        assert sql.endswith("AS ()")

    def test_cypher_body_embedded_verbatim_even_with_dollar_signs(self):
        body = "RETURN '$cypher$' AS s, 1 AS n"
        sql = make_cypher_sql("cognee", body, ["s", "n"])
        assert body in sql
        tag = re.search(r"cypher\('cognee', \$(?P<tag>[0-9a-f]+)\$", sql).group("tag")
        assert tag != "cypher"

    def test_cypher_body_is_not_sql_quoted(self):
        # The body sits between dollar tags; double-quoting it would corrupt
        # the query (single quotes inside the body must stay as-is).
        body = "MATCH (n) WHERE n.name = 'O''Brien' RETURN n"
        sql = make_cypher_sql("cognee", body, ["n"])
        assert body in sql

    def test_graph_name_is_validated(self):
        with pytest.raises(ValueError):
            make_cypher_sql("bad name", "RETURN 1", ["n"])

    def test_special_characters_in_graph_name_rejected(self):
        with pytest.raises(ValueError):
            make_cypher_sql("g;drop", "RETURN 1", ["n"])
