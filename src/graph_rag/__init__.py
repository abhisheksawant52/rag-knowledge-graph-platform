"""RAG Knowledge Graph Platform (GraphRAG).

A GraphRAG platform that extracts entities and relations from documents to
build a knowledge graph in Neo4j, then performs graph-augmented retrieval by
combining graph traversal with vector search to answer questions with cited
sources.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
