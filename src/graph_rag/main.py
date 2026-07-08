"""FastAPI application entrypoint for RAG Knowledge Graph Platform (GraphRAG)."""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from graph_rag.config import get_settings
from graph_rag.logging_config import configure_logging, get_logger
from graph_rag.service import RagService

configure_logging()
logger = get_logger(__name__)

settings = get_settings()
service = RagService(settings)

app = FastAPI(
    title="RAG Knowledge Graph Platform (GraphRAG)",
    version="0.1.0",
    description=(
        "GraphRAG platform: extract entities and relations to build a knowledge "
        "graph in Neo4j, then perform graph-augmented retrieval combining graph "
        "traversal with vector search."
    ),
)


class QueryRequest(BaseModel):
    """Request body for the /query endpoint."""

    question: str
    top_k: int | None = None


class QueryResponse(BaseModel):
    """Response body for the /query endpoint."""

    answer: str
    sources: list[str]


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe endpoint."""
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict[str, str]:
    """Readiness probe endpoint, reflecting service configuration state."""
    return {"status": "ready" if service.is_ready() else "not-ready"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    """Answer a question using graph-augmented retrieval."""
    result = service.answer(request.question, top_k=request.top_k)
    return QueryResponse(answer=result.answer, sources=result.sources)
