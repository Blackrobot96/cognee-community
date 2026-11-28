"""Register the Apache AGE provider and dataset handler with Cognee.

Docs ("Adding a New Graph Database" final checklist): the adapter
package ships a ``register`` helper that must run before Cognee is
configured. Registration is idempotent and executes on package import
(same layout as the typedb sibling). Select the dataset handler with
``GRAPH_DATASET_DATABASE_HANDLER=age_graph``.
"""

from .age_adapter import AgeAdapter

__all__ = ["register"]


def register() -> None:
    """Bind the ``age`` graph provider and the ``age_graph`` dataset
    database handler with Cognee.

    Idempotent — safe to call repeatedly (explicit calls in
    tests/examples plus the import-time call below).
    """
    try:
        from cognee.infrastructure.databases.graph import use_graph_adapter
        from cognee.infrastructure.databases.dataset_database_handler import (
            use_dataset_database_handler,
        )
    except ImportError as ie:
        raise ImportError(
            "cognee is not installed. Install with: pip install cognee asyncpg"
        ) from ie

    use_graph_adapter("age", AgeAdapter)

    # Per-dataset graphs + access-control mode (IMPL.md D6): the dataset
    # queue routes GRAPH_DATASET_DATABASE_HANDLER=age_graph here.
    from .AgeDatasetDatabaseHandler import AgeDatasetDatabaseHandler

    use_dataset_database_handler("age_graph", AgeDatasetDatabaseHandler, "age")


register()
