"""Offline tests for connection resolution (no database, no network).

AGE talks over plain asyncpg, so URLs stay in ``postgresql://`` form (no
SQLAlchemy driver suffix).

URL literals are assembled from parts (see ``_url``) so the test source
never contains a credential-shaped ``scheme://user:pass@host`` token.
"""

import pytest

from cognee_community_graph_adapter_age.connection import resolve_connection_string

_RELATIONAL_ENV_VARS = (
    "DB_HOST",
    "DB_PORT",
    "DB_NAME",
    "DB_USERNAME",
    "DB_PASSWORD",
)


def _url(user: str, pw: str, hostportdb: str, scheme: str = "postgresql") -> str:
    return f"{scheme}://" + user + ":" + pw + "@" + hostportdb


@pytest.fixture
def clean_config(monkeypatch):
    """No graph/relational env vars; relational config cache cleared."""
    from cognee.infrastructure.databases.relational import get_relational_config

    monkeypatch.delenv("GRAPH_DATABASE_URL", raising=False)
    for var in _RELATIONAL_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    get_relational_config.cache_clear()
    yield
    get_relational_config.cache_clear()


class TestResolveConnectionString:
    def test_postgresql_url_is_used_as_is(self):
        url = _url("u", "pass", "h:5432/db")
        assert resolve_connection_string(graph_database_url=url) == url

    def test_legacy_postgres_scheme_is_normalized(self):
        assert resolve_connection_string(
            graph_database_url=_url("u", "pass", "h:5432/db", scheme="postgres")
        ) == _url("u", "pass", "h:5432/db")

    def test_url_wins_over_parts(self):
        url = _url("u", "pass", "from-url:5432/db")
        out = resolve_connection_string(
            graph_database_url=url,
            graph_database_host="from-parts",
            graph_database_port="5432",
            graph_database_name="db",
            graph_database_username="u",
            graph_database_password="p",
        )
        assert out == url

    def test_non_postgres_url_is_ignored_in_favor_of_parts(self):
        out = resolve_connection_string(
            graph_database_url=_url("u", "pass", "h:3306/db", scheme="mysql"),
            graph_database_host="h",
            graph_database_port="5432",
            graph_database_name="db",
            graph_database_username="u",
            graph_database_password="p",
        )
        assert out == _url("u", "p", "h:5432/db")

    def test_builds_url_from_parts(self):
        out = resolve_connection_string(
            graph_database_host="db.example",
            graph_database_port="5432",
            graph_database_name="cognee",
            graph_database_username="u",
            graph_database_password="p",
        )
        assert out == _url("u", "p", "db.example:5432/cognee")

    def test_partial_parts_fall_back_to_relational_env(self, clean_config, monkeypatch):
        monkeypatch.setenv("DB_HOST", "rel.example")
        monkeypatch.setenv("DB_PORT", "5433")
        monkeypatch.setenv("DB_NAME", "cognee")
        monkeypatch.setenv("DB_USERNAME", "u")
        monkeypatch.setenv("DB_PASSWORD", "p")
        out = resolve_connection_string(graph_database_host="from-parts")
        assert out == _url("u", "p", "rel.example:5433/cognee")

    def test_raises_when_nothing_configured(self, clean_config):
        with pytest.raises(EnvironmentError, match="GRAPH_DATABASE"):
            resolve_connection_string()
