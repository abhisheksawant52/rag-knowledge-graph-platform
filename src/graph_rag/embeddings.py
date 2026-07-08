"""Text embedding generation via the OpenAI embeddings API."""

from __future__ import annotations

import math

from graph_rag.config import Settings
from graph_rag.logging_config import get_logger

logger = get_logger(__name__)


class Embeddings:
    """Generates vector embeddings for text using OpenAI's embeddings API.

    The OpenAI client is constructed lazily so importing this module or
    instantiating this class never triggers a network call.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = None

    @property
    def client(self):
        """Lazily construct and cache the OpenAI client."""
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(api_key=self._settings.openai_api_key or None)
        return self._client

    def embed(self, text: str) -> list[float]:
        """Return an embedding vector for a single piece of text.

        Falls back to a small deterministic pseudo-embedding when no API key
        is configured, so vector similarity logic can still be exercised
        offline.
        """
        if not self._settings.openai_api_key:
            logger.warning("OPENAI_API_KEY not set; returning stub embedding")
            return self._stub_embedding(text)

        try:
            response = self.client.embeddings.create(
                model=self._settings.embedding_model,
                input=text,
            )
            return list(response.data[0].embedding)
        except Exception:
            logger.exception("Embedding call failed; falling back to stub embedding")
            return self._stub_embedding(text)

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Return embedding vectors for a batch of texts."""
        return [self.embed(text) for text in texts]

    @staticmethod
    def cosine_similarity(a: list[float], b: list[float]) -> float:
        """Compute cosine similarity between two equal-length vectors."""
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b, strict=False))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    @staticmethod
    def _stub_embedding(text: str, dimensions: int = 8) -> list[float]:
        """Return a small deterministic pseudo-embedding derived from text."""
        seed = sum(ord(c) for c in text) or 1
        return [((seed * (i + 1)) % 97) / 97.0 for i in range(dimensions)]
