# Configuration

All configuration is provided via environment variables (or a `.env` file in
the project root, see `.env.example`) and loaded through
`graph_rag.config.Settings`.

| Variable            | Default                    | Description                                             |
|---------------------|-----------------------------|----------------------------------------------------------|
| `NEO4J_URI`          | `bolt://localhost:7687`    | Bolt connection URI for the Neo4j instance.              |
| `NEO4J_USER`         | `neo4j`                    | Neo4j username.                                          |
| `NEO4J_PASSWORD`     | *(empty)*                  | Neo4j password.                                          |
| `NEO4J_DATABASE`     | `neo4j`                    | Neo4j database name to run queries against.              |
| `OPENAI_API_KEY`     | *(empty)*                  | API key for the OpenAI LLM and embeddings APIs.          |
| `LLM_MODEL`          | `gpt-4o`                   | Chat model used for extraction and answer generation.    |
| `EMBEDDING_MODEL`    | `text-embedding-3-small`   | Embedding model used for vector similarity.              |
| `TOP_K`              | `5`                        | Number of retrieved contexts returned per query.         |
| `MAX_HOPS`           | `2`                        | Maximum graph traversal depth from a seed entity.        |
| `LOG_LEVEL`          | `INFO`                     | Root logging level.                                      |

## Notes

- Leaving `OPENAI_API_KEY` unset does not prevent the service from starting;
  extraction, embeddings, and answering fall back to deterministic stub
  behavior so the API remains usable for local development and tests.
- `/ready` reports `ready` only when the minimal configuration required to
  serve traffic (a Neo4j URI and an embedding model) is present — it does not
  perform live network calls.
- `MAX_HOPS` is an upper bound: any per-request `top_k`/hop override is
  clamped to this value.
