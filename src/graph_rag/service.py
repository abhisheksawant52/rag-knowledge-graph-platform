"""Top-level orchestration of graph-augmented retrieval and answer generation."""

from __future__ import annotations

from dataclasses import dataclass

from graph_rag.config import Settings
from graph_rag.logging_config import get_logger
from graph_rag.retriever import GraphRetriever

logger = get_logger(__name__)


@dataclass(frozen=True)
class AnswerResult:
    """The final answer returned to a caller, with supporting sources."""

    answer: str
    sources: list[str]


class RagService:
    """Orchestrates graph-augmented retrieval, prompting, and answering.

    Wires the GraphRetriever (vector similarity + graph traversal) to an LLM
    call that synthesizes a final answer, citing the retrieved entities as
    sources.
    """

    def __init__(self, settings: Settings, retriever: GraphRetriever | None = None) -> None:
        self._settings = settings
        self._retriever = retriever or GraphRetriever(settings)
        self._client = None

    @property
    def client(self):
        """Lazily construct and cache the OpenAI client used for answering."""
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(api_key=self._settings.openai_api_key or None)
        return self._client

    def is_ready(self) -> bool:
        """Return True if the service is minimally configured to serve traffic.

        Readiness only checks that required configuration is present; it does
        not perform network calls to Neo4j or the LLM provider.
        """
        return bool(self._settings.neo4j_uri) and bool(self._settings.embedding_model)

    def answer(self, question: str, top_k: int | None = None) -> AnswerResult:
        """Answer a question using graph-augmented retrieval.

        Retrieves supporting context via the GraphRetriever, then asks the
        configured LLM to synthesize an answer. Falls back to a deterministic
        stub answer when no LLM API key is configured or the call fails.
        """
        contexts = self._retriever.retrieve(question, top_k=top_k)
        sources = [context.entity for context in contexts]

        if not self._settings.openai_api_key:
            logger.warning("OPENAI_API_KEY not set; returning stub answer")
            return self._stub_answer(question, sources)

        prompt = self._build_prompt(question, contexts)
        try:
            response = self.client.chat.completions.create(
                model=self._settings.llm_model,
                messages=[
                    {"role": "system", "content": self._SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            answer_text = response.choices[0].message.content or ""
        except Exception:
            logger.exception("LLM answer generation failed; falling back to stub answer")
            return self._stub_answer(question, sources)

        return AnswerResult(answer=answer_text, sources=sources)

    _SYSTEM_PROMPT = (
        "You are a helpful assistant that answers questions using the provided "
        "knowledge graph context. Cite the entities you relied on."
    )

    def _build_prompt(self, question: str, contexts: list) -> str:
        context_lines = "\n".join(f"- {c.entity}: {c.content}" for c in contexts)
        return f"Question: {question}\n\nContext:\n{context_lines}\n\nAnswer:"

    def _stub_answer(self, question: str, sources: list[str]) -> AnswerResult:
        """Return a deterministic answer when the LLM is not configured."""
        return AnswerResult(
            answer=f"[stub answer] No LLM configured; retrieved {len(sources)} source(s) for: {question}",
            sources=sources,
        )
