"""Tool modules for the agentic RAG system."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentic_rag.config import Settings
from agentic_rag.retrieval.citations import CitationLog
from agentic_rag.tools.registry import ToolRegistry
from agentic_rag.tools.search_documents import (
    SearchBudget,
    build_search_documents_tool,
)

if TYPE_CHECKING:
    from agentic_rag.embeddings import EmbeddingClient
    from agentic_rag.store import ReadableStore


def build_default_registry(
    settings: Settings,
    embedder: EmbeddingClient,
    store: ReadableStore,
    *,
    budget: SearchBudget | None = None,
    citations: CitationLog | None = None,
) -> ToolRegistry:
    """Build the default registry with only the ``search_documents`` tool."""
    # Check ``is None`` explicitly: CitationLog implements __len__, so an empty
    # log is falsy and ``citations or CitationLog()`` would discard the caller's log.
    active_budget = SearchBudget(settings.max_searches) if budget is None else budget
    active_citations = CitationLog() if citations is None else citations

    schema, handler = build_search_documents_tool(
        settings=settings,
        embedder=embedder,
        store=store,
        budget=active_budget,
        citations=active_citations,
    )

    def reset_state() -> None:
        active_budget.reset()
        active_citations.reset()

    registry = ToolRegistry()
    registry.register(schema, handler, reset=reset_state)
    return registry


__all__ = ["build_default_registry"]
