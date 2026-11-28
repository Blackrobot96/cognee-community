"""Example usage of the Apache AGE community adapter for Cognee.

Requires a running PostgreSQL server with the Apache AGE extension (default:
postgresql://cognee:***@localhost:5433/cognee, the bundled compose file)
and an LLM API key in the environment (see the repo README).
"""

import asyncio
import os
import pathlib

# Per-dataset AGE graphs for cognee's backend access control (read at engine
# creation, so it must be set before cognee builds its config).
os.environ.setdefault("GRAPH_DATASET_DATABASE_HANDLER", "age_graph")

import cognee

# NOTE: Importing register lets cognee know it can use the AGE graph adapter
from cognee_community_graph_adapter_age import register


async def main():
    # Configure cognee to use Apache AGE
    cognee.config.set_graph_database_provider("age")
    register()

    # Set up your connection (the compose file's defaults shown)
    cognee.config.set_graph_db_config(
        {
            "graph_database_url": os.environ.get(
                "GRAPH_DATABASE_URL", "postgresql://cognee:***@localhost:5433/cognee"
            ),
            "graph_dataset_database_handler": "age_graph",
        }
    )

    # Optional: Set custom data and system directories
    system_path = pathlib.Path(__file__).parent
    cognee.config.system_root_directory(os.path.join(system_path, ".cognee_system"))
    cognee.config.data_root_directory(os.path.join(system_path, ".data_storage"))

    sample_data = [
        "Apache AGE is a graph database extension for PostgreSQL.",
        "It implements the openCypher query language on top of Postgres.",
        "Knowledge graphs represent entities and the relationships between them.",
        "Cognee builds AI memory by combining knowledge graphs with vector search.",
    ]

    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)

    print("Adding data to Cognee...")
    await cognee.add(sample_data, "age_knowledge")

    print("Processing data with Cognee...")
    await cognee.cognify(["age_knowledge"])

    print("Searching for insights...")
    search_results = await cognee.search(
        query_type=cognee.SearchType.GRAPH_COMPLETION,
        query_text="How does cognee use knowledge graphs?",
    )

    print(f"Found {len(search_results)} insights:")
    for index, result in enumerate(search_results, 1):
        print(f"{index}. {result}")

    # A look at what landed in Apache AGE: the dataset's graph lives in its
    # own AGE graph, and raw Cypher goes through the adapter's query().
    from cognee.context_global_variables import set_database_global_context_variables
    from cognee.infrastructure.databases.graph import get_graph_engine
    from cognee.modules.data.methods import get_datasets_by_name
    from cognee.modules.users.methods import get_default_user

    user = await get_default_user()
    dataset = (await get_datasets_by_name(["age_knowledge"], user.id))[0]
    async with set_database_global_context_variables(
        dataset.id, dataset.owner_id  # type: ignore[reportArgumentType]
    ):
        graph = await get_graph_engine()
    print(f"\nAGE graph: {graph.graph_name}")  # type: ignore[reportAttributeAccessIssue]
    counts = await graph.query("MATCH (n:Entity) RETURN count(n) AS total", {})
    print(f"  {counts[0]['total']} nodes")
    entities = await graph.query(
        "MATCH (n:Entity) WHERE n.name = $name RETURN n.name AS name LIMIT 5",
        {"name": "Entity"},
    )
    print("  first entities:", ", ".join(row["name"] for row in entities))


if __name__ == "__main__":
    asyncio.run(main())
