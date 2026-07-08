# Architecture

## Overview

RAG Knowledge Graph Platform (GraphRAG) has two pipelines: an offline/batch
**graph build** pipeline that turns raw documents into a knowledge graph, and
an online **query** pipeline that answers questions using graph-augmented
retrieval.

## Components

### Knowledge graph build pipeline

- **`graph_rag.builder.KnowledgeGraphBuilder`** — orchestrates the build:
  chunks incoming document text, sends each chunk through extraction, and
  upserts the resulting entities and relations into the graph store.
- **`graph_rag.extraction.EntityRelationExtractor`** — uses an LLM (OpenAI
  chat completion) to identify entities and relations in a chunk of text. If
  no API key is configured, it returns a small deterministic stub so the
  pipeline can run end-to-end offline.
- **`graph_rag.embeddings.Embeddings`** — computes vector embeddings for
  entities (via the OpenAI embeddings API) so they can later be compared to a
  query vector for similarity search.
- **`graph_rag.graph_store.Neo4jGraphStore`** — wraps the Neo4j Python driver.
  Upserts `Entity` nodes and `RELATES_TO` relationships with `MERGE` Cypher
  statements, and exposes a bounded Cypher traversal (`traverse`) for
  multi-hop graph queries.

### Query pipeline

- **`graph_rag.retriever.GraphRetriever`** — combines vector similarity with
  graph traversal. It embeds the incoming query, picks a seed entity,
  traverses the graph outward from that seed up to `MAX_HOPS`, scores each
  reachable entity by cosine similarity to the query embedding, and returns
  the top `TOP_K` results.
- **`graph_rag.service.RagService`** — orchestrates the query pipeline end to
  end: calls the retriever for context, builds a grounded prompt, calls the
  LLM to synthesize an answer, and returns the answer together with the list
  of source entities used.
- **`graph_rag.main`** — the FastAPI application exposing `/health`, `/ready`,
  and `/query`.

## Request flow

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

## Design notes

- All external clients (Neo4j driver, OpenAI client) are constructed lazily
  on first use, never at import time or in constructors, so the app can be
  imported and tested without live credentials or network access.
- Traversal depth is always clamped to the configured `MAX_HOPS`, even if a
  caller requests a deeper traversal, to bound query cost.
- When `OPENAI_API_KEY` is unset, extraction, embeddings, and answering fall
  back to deterministic stub behavior instead of failing, so the service
  remains usable in local/offline development.
