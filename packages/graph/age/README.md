# Cognee Community Graph Adapter - Apache AGE

This package provides an [Apache AGE](https://age.apache.org) graph database
adapter for the Cognee framework. Apache AGE turns PostgreSQL into a graph
database: cognee's knowledge graph lives in standard Postgres, queried with
openCypher through the AGE extension.

> **Experimental.** This is a community-maintained plugin outside the main
> cognee repository. It targets cognee **1.6.1** and Apache AGE **1.8** on
> PostgreSQL **18** (the versions its test suite runs against).

## Installation

```bash
pip install cognee-community-graph-adapter-age
```

Or locally from this directory:

```bash
uv sync
```

The `dev` group (pytest) is installed by `uv sync` by default.

## Usage

```python
import asyncio

import cognee
from cognee.infrastructure.databases.graph import get_graph_engine
from cognee_community_graph_adapter_age import register


async def main():
    # Register the AGE adapter (idempotent)
    register()

    # Configure cognee to use Apache AGE
    cognee.config.set_graph_database_provider("age")

    # Full connection URL (the standard way — see Configuration below)
    cognee.config.set_graph_db_config(
        {
            "graph_database_url": "postgresql://cognee:***@localhost:5432/cognee",
            # Shared AGE graph name for single-user runs
            # (access-control-off); per-dataset runs name their own.
            "graph_database_name": "cognee",
            # One AGE graph per dataset for cognee's backend access control
            # (on by default).
            "graph_dataset_database_handler": "age_graph",
        }
    )

    await cognee.add(["Apache AGE is a graph database extension for PostgreSQL."], "my_dataset")
    await cognee.cognify(["my_dataset"])
    results = await cognee.search(
        query_type=cognee.SearchType.GRAPH_COMPLETION,
        query_text="What is Apache AGE?",
    )

    graph_engine = await get_graph_engine()
    nodes, edges = await graph_engine.get_graph_data()


if __name__ == "__main__":
    asyncio.run(main())
```

## Requirements

- Python >= 3.10, < 3.14
- PostgreSQL **18** with the Apache AGE **1.8** extension (the bundled
  compose file ships `apache/age:release_PG18_1.8.0`)
- `asyncpg` (installed automatically)
- An LLM API key for the full cognee pipeline (see the repository README)

### Running Apache AGE

Any PostgreSQL server with the AGE extension works, or the bundled compose
file, which starts the pinned image on host port `5433` (so it does not
collide with a local Postgres on `5432`) with a named volume for the data:

```bash
docker compose -f examples/docker/docker-compose.yml up -d --wait
export GRAPH_DATABASE_URL="postgresql://cognee:***@localhost:5433/cognee"
```

The image preloads AGE (`shared_preload_libraries=age`) and creates the
`age` extension, so no custom command or `CREATE EXTENSION` is needed
(`CREATE EXTENSION` is retried best-effort for servers where the current
user lacks the privilege).

`docker compose -f examples/docker/docker-compose.yml down -v` removes the
server and its data.

## Configuration

Configure via `set_graph_db_config()` or the `GRAPH_DATABASE_*` environment
variables.

| Key | Default | Description |
|-----|---------|-------------|
| `graph_database_url` | – | Full `postgresql://` URL (a `postgres://` scheme is normalized). The recommended way to connect: cognee's factory forwards the URL — but not a host — to community adapters, so a graph-dedicated Postgres needs the URL |
| `graph_database_host` / `graph_database_port` | – | Parts connection; used when the adapter is constructed directly, or together with the full set below |
| `graph_database_username` / `graph_database_password` | – | Postgres user credentials |
| `graph_database_name` | `cognee` | The AGE **graph** (namespace) for shared runs; in access-control mode this key carries each dataset's own graph name |
| `graph_database_dbname` | `cognee` | The Postgres **database** the graphs live in (direct construction; via the factory it is the URL's database) |
| `graph_dataset_database_handler` | – | Set to `age_graph` for one AGE graph per dataset (backend access control) |

Resolution order for the connection: an explicit `graph_database_url`, then
full host/port/username/password/database parts, then cognee's relational
`DB_*` config (when AGE's Postgres is also cognee's relational database).
`EnvironmentError` when nothing usable is configured.

The shared graph name is taken, in order, from the adapter's
`graph_database_name` argument, the factory's per-dataset name (the config's
`graph_database_name`), the `AGE_GRAPH_NAME` environment variable, and
defaults to `cognee`.

| Variable | Default | Description |
|----------|---------|-------------|
| `AGE_GRAPH_NAME` | – | Fallback shared graph name when no config name is set |
| `GRAPH_DATABASE_SKIP_LOAD` / `SKIP_LOAD` | `false` | `true` for managed Postgres hosts that preload AGE and reject per-session `LOAD 'age'` |

All are read when an adapter is constructed. Cognee caches one adapter per
dataset, so a change takes effect for adapters created afterwards, not for
ones already in the cache.

### Multi-tenant / backend access control

Cognee's backend access control (on by default in cognee 1.x) maps each
dataset to its own graph database through a dataset database handler. This
package registers one for Apache AGE — one AGE graph per dataset, named
`cognee_<dataset uuid hex>`, inside the configured Postgres database — under
the handler key `age_graph`. Select it alongside the provider, either in
`set_graph_db_config()` (as in the Usage example) or via the environment:

```bash
export GRAPH_DATABASE_PROVIDER="age"
export GRAPH_DATABASE_URL="postgresql://cognee:***@localhost:5432/cognee"
export GRAPH_DATASET_DATABASE_HANDLER="age_graph"
```

Without it, cognee falls back to its default handler and refuses to run
pipelines against the AGE provider unless `ENABLE_BACKEND_ACCESS_CONTROL=false`.

#### Deployment modes

| `ENABLE_BACKEND_ACCESS_CONTROL` | Graph layout | When to use |
|---|---|---|
| `true` (cognee default) | One AGE graph per dataset, `cognee_<uuid>`; cognee's user/role/tenant permissions gate every read, write, and delete | Multi-user or multi-tenant deployments, per-dataset lifecycle (delete a dataset, drop its graph) |
| `false` | One shared AGE graph (`graph_database_name`, default `cognee`) for every dataset and user; `prune_system` empties it but keeps the graph | Single-user scripts |

What the isolation does and does not give you:

- **Isolation is per graph.** Dataset graphs never share nodes, so a query
  against one dataset cannot see another's data. Cognee's permission checks
  decide which datasets (and so which graphs) a user may touch;
  `tests/e2e/test_permissions.py` exercises this end to end.
- **One service account.** Every dataset graph is opened with the
  credentials in the graph config, so those should belong to a dedicated
  Postgres user for cognee rather than a shared admin.
- **Lifecycle.** `create_dataset` provisions the graph (with its labels) up
  front, so a wrong address or bad credentials fail at dataset creation
  rather than mid-cognify. `delete_dataset` and `prune_system` drop the
  graph, cascading its labels; the handler refuses to drop anything not
  named `cognee_<32 hex chars>`, the only shape it ever creates.
- **Housekeeping.** Every dataset graph is visible to standard Postgres
  tooling (`SELECT name FROM ag_catalog.ag_graph`), and `cognee_<uuid hex>`
  names map back to `dataset.id.hex` in cognee's relational store.

See the
[`.env.template`](https://github.com/topoteretes/cognee/blob/main/.env.template)
from the main cognee repository for a complete environment template.

## Features

- Implements cognee's full 21-method `GraphDBInterface`: node/edge CRUD,
  traversal, `get_graph_data`, the analytics tier (`get_graph_metrics`,
  `get_nodeset_subgraph`, `get_neighborhood`, `get_filtered_graph_data`),
  and Cypher search support (`supports_cypher_queries = True`)
- Async API over a `asyncpg` connection pool; the graph self-bootstraps on
  first use (idempotent `create_graph` plus `Entity`/`EDGE` label
  creation)
- Batched writes: a two-phase upsert deduplicates the batch (last write
  wins, source-ref tags unioned), reads the existing rows, creates new
  vertices in one comma-joined Cypher statement, and updates changed ones
  per row — per edge `MERGE` keyed on (source, target, type)
- Raw Cypher via `graph_engine.query()`; parameters are inlined as agtype
  literals and rows come back as dicts keyed by the `RETURN` aliases
- Compatible with cognee's add/cognify/search

### How the graph is modeled

Each cognee dataset (or the shared instance) is one AGE graph. Inside it
there is a single vertex label `Entity` and a single edge label `EDGE`:
cognee's node labels and relationship names are stored in the properties
payload, and cognee's string node id is kept in the `id` property rather
than in AGE's internal `graphid` key (AGE 1.8 exposes no bigint-to-graphid
cast, so rows are addressed through `properties -> 'id'`). The full node
payload is stored as the JSON `properties` agtype column.

Node upserts are two-phase: the batch is deduplicated (last write wins,
source-ref tags unioned), existing vertices are read back, new ones are
created in a single comma-joined `CREATE` statement, and changed ones are
updated one at a time. Property keys that are not valid Cypher identifiers
route through a SQL `INSERT`/`UPDATE` with the payload passed as an
`::agtype` parameter instead of an inlined literal. Edges are `MERGE`d one
at a time, keyed on (source, target, relationship).

### Limitations

- No graph-native provenance lookups: `find_nodes_by_source_ref` /
  `get_graph_metadata` raise `UnsupportedProvenanceCapability` and
  `supports_per_row_source_refs` is `False`. Source-ref attachment is still
  stored on the node's properties (cognee's base behavior), and deletion
  relies on cognee's relational provenance ledger, which the e2e tier
  verifies end to end.
- `supports_incremental_chunk_updates` is `False`: `update_chunk_index`
  only moves a node's single positional `chunk_index`, and
  `set_node_feedback_weights` is not implemented.
- `query()` runs one Cypher statement per call; neighborhood queries use
  iterative breadth-first expansion instead of variable-length paths.
- Node ids containing separator characters are safe (property-keyed
  addressing), but raw Cypher written against the graph must match nodes by
  their `id` property: `MATCH (n:Entity) WHERE n.id = '...'`.

## Example

See `examples/example.py` for a full workflow (add data, cognify, search,
then a look at the resulting AGE graph through raw Cypher) against the
bundled compose server.

## Running tests

```bash
uv run pytest tests/unit -q                       # offline contract tests, no server needed
COGNEE_AGE_TESTS=1 uv run pytest tests/integration -q   # adapter against a live AGE (GRAPH_DATABASE_HOST/PORT/USERNAME/PASSWORD/DBNAME)
RUN_E2E_TESTS=1 uv run pytest tests/e2e -q         # cognee's shared suite + permissions (+ LLM key; EMBEDDING_PROVIDER=fastembed for local embeddings)
```

The e2e tier warns about any per-dataset graph a test leaves on the server;
set `AGE_E2E_SWEEP=1` (CI does) to have it drop them, which is only safe
when nothing else uses that server. CI itself (`.github/workflows/
test_age.yml`) runs the unit and integration tiers against an
`apache/age:release_PG18_1.8.0` service container and the e2e tier when
`LLM_API_KEY`/`EMBEDDING_API_KEY` repository secrets are set.

## License

This project is licensed under the Apache License 2.0.
