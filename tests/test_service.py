"""Unit tests for domain behavior that require no network access."""

from graph_rag.config import Settings
from graph_rag.extraction import Entity, ExtractionResult, Relation
from graph_rag.retriever import GraphRetriever
from graph_rag.service import RagService


def test_entity_and_relation_construction() -> None:
    entity = Entity(name="Ada Lovelace", type="Person", description="Mathematician")
    relation = Relation(
        source="Ada Lovelace",
        target="Analytical Engine",
        relation_type="WORKED_ON",
    )
    result = ExtractionResult(entities=[entity], relations=[relation])

    assert result.entities[0].name == "Ada Lovelace"
    assert result.relations[0].relation_type == "WORKED_ON"


def test_retriever_bounds_hops_to_max_hops_setting() -> None:
    settings = Settings(max_hops=2)
    retriever = GraphRetriever(settings)

    assert retriever._bounded_hops(None) == 2
    assert retriever._bounded_hops(5) == 2
    assert retriever._bounded_hops(1) == 1
    assert retriever._bounded_hops(-1) == 0


def test_service_is_ready_reflects_config() -> None:
    settings = Settings(neo4j_uri="bolt://localhost:7687", embedding_model="text-embedding-3-small")
    service = RagService(settings)

    assert service.is_ready() is True


def test_service_is_ready_false_when_embedding_model_missing() -> None:
    settings = Settings(embedding_model="")
    service = RagService(settings)

    assert service.is_ready() is False
