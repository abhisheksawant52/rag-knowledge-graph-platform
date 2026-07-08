# RAG Knowledge Graph Platform (GraphRAG)

GraphRAG platform: extract entities and relations to build a knowledge graph in Neo4j, then perform graph-augmented retrieval combining graph traversal with vector search.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/abhisheksawant52/rag-knowledge-graph-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/abhisheksawant52/rag-knowledge-graph-platform/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

## Overview

RAG Knowledge Graph Platform (GraphRAG) is a service that turns unstructured
documents into a queryable knowledge graph, and then answers natural-language
questions by combining graph traversal with vector similarity search. Rather
than retrieving isolated text chunks, GraphRAG surfaces entities and their
relationships, so an answer can be grounded in facts that span multiple
documents connected through a shared entity.

Documents are processed offline by a knowledge-graph builder: text is
chunked, entities and relations are extracted with an LLM, and both are
written into Neo4j alongside vector embeddings. At query time, the API embeds
the incoming question, seeds a graph traversal from the closest matching
entity, expands outward up to a configurable number of hops, and asks an LLM
to synthesize an answer grounded in the retrieved entities.

The project is built as a small, dependency-light FastAPI service so it is
straightforward to run locally, containerize, and deploy to Kubernetes.

## Architecture

```mermaid
flowchart LR
    subgraph Build["Knowledge graph build"]
        DOC[Documents] --> KGB[KnowledgeGraphBuilder]
        KGB --> ERE[EntityRelationExtractor]
        KGB --> EMB[Embeddings]
        ERE --> NEO[(Neo4j Graph Store)]
        EMB --> NEO
    end

    subgraph Query["Graph-augmented query"]
        USER[User] --> API[FastAPI API]
        API --> GR[GraphRetriever]
        GR --> NEO
        GR --> LLM[LLM]
        LLM --> API
        API --> USER
    end
```

Core components:

- **KnowledgeGraphBuilder** — chunks documents and drives extraction + storage.
- **EntityRelationExtractor** — LLM-based entity/relation extraction.
- **Embeddings** — OpenAI embeddings for vector similarity.
- **Neo4jGraphStore** — Neo4j driver wrapper for upserts and Cypher traversal.
- **GraphRetriever** — combines vector similarity with bounded graph traversal.
- **RagService** — orchestrates retrieval, prompting, and answer generation.

See [docs/architecture.md](docs/architecture.md) for details.

## Features

- Entity and relation extraction from raw text via an LLM
- Knowledge graph construction and storage in Neo4j
- Graph-augmented retrieval: vector similarity seeded, graph traversal expanded
- Configurable traversal depth (`MAX_HOPS`) and result size (`TOP_K`)
- Graceful offline fallbacks when Neo4j/OpenAI credentials are not configured
- FastAPI service with health, readiness, and query endpoints
- Container image and Kubernetes manifests for deployment

## Tech Stack

- Python 3.11+, FastAPI, Uvicorn, Pydantic v2 / pydantic-settings
- Neo4j (graph database) via the official `neo4j` Python driver
- OpenAI API for LLM completions and embeddings
- Docker (multi-stage build), Kubernetes manifests
- Ruff, Black, Pytest, pre-commit, GitHub Actions CI

## Getting Started

### Prerequisites

- Python 3.11 or 3.12
- A running Neo4j instance (e.g. `docker run -p 7687:7687 -p 7474:7474 neo4j:5`)
- An OpenAI API key (optional for local development — the service falls back
  to deterministic stub behavior without one)

### Install

```bash
make install
```

### Configure

```bash
cp .env.example .env
# edit .env with your Neo4j and OpenAI credentials
```

### Run

```bash
make run
```

The API is served at `http://localhost:8000`. Try:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How is Neo4j used in this system?"}'
```

## Project Structure

```
.
├── src/graph_rag/
│   ├── __init__.py
│   ├── main.py             # FastAPI app and routes
│   ├── config.py           # Settings (env-driven configuration)
│   ├── logging_config.py   # Logging setup
│   ├── extraction.py       # EntityRelationExtractor
│   ├── embeddings.py       # Embeddings (OpenAI)
│   ├── graph_store.py      # Neo4jGraphStore
│   ├── builder.py          # KnowledgeGraphBuilder
│   ├── retriever.py        # GraphRetriever
│   └── service.py          # RagService orchestration
├── tests/
│   ├── test_health.py
│   └── test_service.py
├── docs/
│   ├── architecture.md
│   └── configuration.md
├── k8s/
│   ├── deployment.yaml
│   └── service.yaml
├── Dockerfile
├── Makefile
├── pyproject.toml
└── requirements.txt
```

## Configuration

Configuration is provided via environment variables or a `.env` file (see
[`.env.example`](.env.example)). Full reference:
[docs/configuration.md](docs/configuration.md).

| Variable         | Default                  |
|------------------|---------------------------|
| `NEO4J_URI`      | `bolt://localhost:7687`  |
| `NEO4J_USER`     | `neo4j`                  |
| `NEO4J_PASSWORD` | *(empty)*                |
| `NEO4J_DATABASE` | `neo4j`                  |
| `OPENAI_API_KEY` | *(empty)*                |
| `LLM_MODEL`      | `gpt-4o`                 |
| `EMBEDDING_MODEL`| `text-embedding-3-small` |
| `TOP_K`          | `5`                      |
| `MAX_HOPS`       | `2`                      |
| `LOG_LEVEL`      | `INFO`                   |

## Deployment

### Docker

```bash
make docker
docker run --env-file .env -p 8000:8000 rag-knowledge-graph-platform:latest
```

The image is a multi-stage build that runs as a non-root user and exposes a
container `HEALTHCHECK` against `/health`.

### Kubernetes

```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

The Deployment probes `/health` (liveness) and `/ready` (readiness), runs as
a non-root user, and sets CPU/memory requests and limits. The Service exposes
port `80`, forwarding to the container's port `8000`.

## Contributing

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) for
development setup, coding standards, and the pull request process.

## Security

Please see [SECURITY.md](SECURITY.md) for our supported versions and how to
report a vulnerability responsibly.

## License

Licensed under the [MIT License](LICENSE).
