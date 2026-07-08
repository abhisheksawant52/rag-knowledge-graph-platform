"""Builds a knowledge graph from raw documents."""

from __future__ import annotations

from dataclasses import dataclass

from graph_rag.config import Settings
from graph_rag.embeddings import Embeddings
from graph_rag.extraction import EntityRelationExtractor
from graph_rag.graph_store import Neo4jGraphStore
from graph_rag.logging_config import get_logger

logger = get_logger(__name__)

_DEFAULT_CHUNK_SIZE = 1000


@dataclass(frozen=True)
class BuildResult:
    """Summary of a knowledge graph build run."""

    chunks_processed: int
    entities_upserted: int
    relations_upserted: int


class KnowledgeGraphBuilder:
    """Chunks documents, extracts entities/relations, and populates the graph.

    Pipeline: chunk text -> extract entities/relations -> upsert nodes/edges
    into Neo4j -> compute and store embeddings for downstream vector search.
    """

    def __init__(
        self,
        settings: Settings,
        extractor: EntityRelationExtractor | None = None,
        graph_store: Neo4jGraphStore | None = None,
        embeddings: Embeddings | None = None,
    ) -> None:
        self._settings = settings
        self._extractor = extractor or EntityRelationExtractor(settings)
        self._graph_store = graph_store or Neo4jGraphStore(settings)
        self._embeddings = embeddings or Embeddings(settings)

    def chunk_text(self, text: str, chunk_size: int = _DEFAULT_CHUNK_SIZE) -> list[str]:
        """Split raw text into roughly ``chunk_size`` character chunks."""
        text = text.strip()
        if not text:
            return []
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    def build_from_text(self, document_id: str, text: str) -> BuildResult:
        """Run the full build pipeline for a single document's text.

        Returns a BuildResult summarizing how much was processed and written.
        """
        chunks = self.chunk_text(text)
        entities_count = 0
        relations_count = 0

        for chunk in chunks:
            result = self._extractor.extract(chunk)

            for entity in result.entities:
                self._graph_store.upsert_entity(entity)
                # Embeddings are computed so the retriever can later combine
                # vector similarity with graph traversal for this entity.
                self._embeddings.embed(f"{entity.name}: {entity.description}")
                entities_count += 1

            for relation in result.relations:
                self._graph_store.upsert_relation(relation)
                relations_count += 1

        logger.info(
            "Built graph for document %s: %d chunks, %d entities, %d relations",
            document_id,
            len(chunks),
            entities_count,
            relations_count,
        )
        return BuildResult(
            chunks_processed=len(chunks),
            entities_upserted=entities_count,
            relations_upserted=relations_count,
        )
