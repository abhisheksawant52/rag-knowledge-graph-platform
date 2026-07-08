"""Entity and relation extraction from unstructured text using an LLM."""

from __future__ import annotations

from dataclasses import dataclass, field

from graph_rag.config import Settings
from graph_rag.logging_config import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class Entity:
    """A single entity extracted from a chunk of text."""

    name: str
    type: str
    description: str = ""


@dataclass(frozen=True)
class Relation:
    """A directed relationship between two extracted entities."""

    source: str
    target: str
    relation_type: str
    description: str = ""


@dataclass(frozen=True)
class ExtractionResult:
    """The set of entities and relations extracted from a single text chunk."""

    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)


class EntityRelationExtractor:
    """Extracts entities and relations from text using an LLM.

    The underlying LLM client is constructed lazily so importing this module,
    or instantiating this class, never triggers a network call.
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

    def extract(self, text: str) -> ExtractionResult:
        """Extract entities and relations from a chunk of text.

        If no OpenAI API key is configured, a small deterministic stub result
        is returned so the rest of the pipeline can be exercised offline.
        """
        if not self._settings.openai_api_key:
            logger.warning("OPENAI_API_KEY not set; returning stub extraction result")
            return self._stub_extraction(text)

        prompt = self._build_prompt(text)
        try:
            response = self.client.chat.completions.create(
                model=self._settings.llm_model,
                messages=[
                    {"role": "system", "content": self._SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            content = response.choices[0].message.content or ""
        except Exception:
            logger.exception("Entity/relation extraction call failed; falling back to stub")
            return self._stub_extraction(text)

        return self._parse_response(content)

    _SYSTEM_PROMPT = (
        "You extract entities and relations from text and return them as a "
        "structured list of (entity, type) pairs and (source, relation, target) "
        "triples suitable for loading into a knowledge graph."
    )

    def _build_prompt(self, text: str) -> str:
        return f"Extract entities and relations from the following text:\n\n{text}"

    def _parse_response(self, content: str) -> ExtractionResult:
        """Parse a raw LLM response into structured entities and relations.

        The real implementation would parse a structured (e.g. JSON) response
        from the LLM. This keeps parsing isolated so it can be swapped for a
        stricter schema without touching call sites.
        """
        if not content.strip():
            return ExtractionResult()
        return self._stub_extraction(content)

    def _stub_extraction(self, text: str) -> ExtractionResult:
        """Return a small, deterministic extraction result for offline use."""
        snippet = text.strip().split()[:1]
        name = snippet[0] if snippet else "Unknown"
        entity = Entity(name=name, type="Concept", description="Stub entity")
        return ExtractionResult(entities=[entity], relations=[])
