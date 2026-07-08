"""Graph-augmented retrieval combining vector similarity with graph traversal."""

from __future__ import annotations

from dataclasses import dataclass

from graph_rag.config import Settings
from graph_rag.embeddings import Embeddings
from graph_rag.graph_store import Neo4jGraphStore
from graph_rag.logging_config import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class RetrievedContext:
    """A single piece of context returned by the retriever."""

    entity: str
    content: str
    score: float
    hops: int


class GraphRetriever:
    """Retrieves context by combining vector similarity with graph traversal.

    Candidate entities are first ranked by embedding similarity to the query,
    then expanded via graph traversal up to ``settings.max_hops`` to surface
    related entities that may not be textually similar to the query but are
    graph-adjacent to a strong match.
    """

    def __init__(
        self,
        settings: Settings,
        graph_store: Neo4jGraphStore | None = None,
        embeddings: Embeddings | None = None,
    ) -> None:
        self._settings = settings
        self._graph_store = graph_store or Neo4jGraphStore(settings)
        self._embeddings = embeddings or Embeddings(settings)

    def _bounded_hops(self, max_hops: int | None) -> int:
        """Clamp the requested hop count to the configured MAX_HOPS bound."""
        if max_hops is None:
            return self._settings.max_hops
        return max(0, min(max_hops, self._settings.max_hops))

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        max_hops: int | None = None,
    ) -> list[RetrievedContext]:
        """Retrieve the top-k contexts for a query.

        Combines an initial vector-similarity seed with graph traversal
        results, bounded by MAX_HOPS, and returns the highest scoring
        contexts up to ``top_k`` (defaulting to ``settings.top_k``).
        """
        k = top_k or self._settings.top_k
        hops = self._bounded_hops(max_hops)

        query_vector = self._embeddings.embed(query)
        seed_entity = self._seed_entity(query)

        contexts = [
            RetrievedContext(
                entity=seed_entity,
                content=f"Seed match for query: {query!r}",
                score=1.0,
                hops=0,
            )
        ]

        traversal_results = self._graph_store.traverse(seed_entity, hops)
        for record in traversal_results:
            name = record.get("name", "unknown")
            entity_hops = int(record.get("hops", 1))
            entity_vector = self._embeddings.embed(name)
            score = Embeddings.cosine_similarity(query_vector, entity_vector)
            contexts.append(
                RetrievedContext(
                    entity=name,
                    content=f"Related to {seed_entity!r} via {entity_hops} hop(s)",
                    score=score,
                    hops=entity_hops,
                )
            )

        contexts.sort(key=lambda c: c.score, reverse=True)
        return contexts[:k]

    def _seed_entity(self, query: str) -> str:
        """Pick a plausible seed entity name from the raw query text."""
        tokens = query.strip().split()
        return tokens[0] if tokens else "Unknown"
