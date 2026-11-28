"""graph_db_config must hand the factory a complete connection.

Cognee 1.6.1's factory forwards only graph_database_url / username /
password / port / key / database_name to a registered community adapter
(no host), so the e2e config has to carry a full postgresql:// URL;
otherwise the adapter's resolver falls through to the relational DB_*
fallback and fails on a graph-dedicated Postgres.
"""

import support


def test_graph_db_config_builds_factory_url(monkeypatch):
    monkeypatch.delenv("GRAPH_DATABASE_URL", raising=False)
    monkeypatch.setenv("GRAPH_DATABASE_HOST", "h1")
    monkeypatch.setenv("GRAPH_DATABASE_PORT", "5433")
    monkeypatch.setenv("GRAPH_DATABASE_USERNAME", "u1")
    monkeypatch.setenv("GRAPH_DATABASE_" + "PASSWORD", "pw1")
    monkeypatch.setenv("GRAPH_DATABASE_DBNAME", "prod_db")

    cfg = support.graph_db_config()

    # Full URL for the factory path ...
    assert cfg["graph_database_url"] == "postgresql://u1:pw1@h1:5433/prod_db"
    # ... and the shared e2e graph name, not the Postgres DB name (the
    # factory's database_name is the AGE graph name in access-control-off
    # runs).
    assert cfg["graph_database_name"] == support.E2E_GRAPH
    assert cfg["graph_dataset_database_handler"] == "age_graph"


def test_graph_db_config_explicit_url_wins(monkeypatch):
    monkeypatch.setenv("GRAPH_DATABASE_URL", "postgresql://a:b@c:1/d")

    cfg = support.graph_db_config()

    assert cfg["graph_database_url"] == "postgresql://a:b@c:1/d"
