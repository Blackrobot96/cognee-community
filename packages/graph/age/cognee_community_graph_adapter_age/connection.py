"""Resolve the Postgres connection for the Apache AGE adapter.

AGE is queried through plain asyncpg (no SQLAlchemy), so the resolved URL
stays in ``postgresql://`` form.
"""


def resolve_connection_string(
    graph_database_url: str = "",
    graph_database_username: str = "",
    graph_database_password: str = "",
    graph_database_host: str = "",
    graph_database_port: str = "",
    graph_database_name: str = "",
) -> str:
    """Build a ``postgresql://`` URL from graph config or relational env.

    Priority: explicit Postgres URL > full set of connection parts >
    relational ``DB_*`` environment config (cognee's relational config).
    Raises ``EnvironmentError`` when nothing usable is configured.
    """
    if graph_database_url:
        if graph_database_url.startswith("postgres://"):
            return "postgresql://" + graph_database_url[len("postgres://") :]
        if graph_database_url.startswith("postgresql://"):
            return graph_database_url
        # Not a Postgres URL: ignore it and fall through to parts/env.

    if (
        graph_database_host
        and graph_database_port
        and graph_database_name
        and graph_database_username
        and graph_database_password
    ):
        return (
            f"postgresql://{graph_database_username}:{graph_database_password}"
            f"@{graph_database_host}:{graph_database_port}/{graph_database_name}"
        )

    from cognee.infrastructure.databases.relational import get_relational_config

    relational_config = get_relational_config()
    db_username = relational_config.db_username
    db_password = relational_config.db_password
    db_host = relational_config.db_host
    db_port = relational_config.db_port
    db_name = relational_config.db_name

    if not (db_host and db_port and db_name and db_username and db_password):
        raise EnvironmentError(
            "Missing Postgres connection settings for the Apache AGE adapter. "
            "Set GRAPH_DATABASE_URL or GRAPH_DATABASE_HOST/PORT/NAME/USERNAME/"
            "PASSWORD (or the relational DB_* environment variables)."
        )

    return f"postgresql://{db_username}:{db_password}@{db_host}:{db_port}/{db_name}"
