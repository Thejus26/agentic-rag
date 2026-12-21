"""The ``search_documents`` tool and its per-question search budget."""

from __future__ import annotations

import logging
import time
from typing import Any

from agentic_rag.config import MAX_QUERY_CHARS, Settings
from agentic_rag.embeddings import EmbeddingClient
from agentic_rag.errors import (
    EmbeddingError,
    InvalidArgumentsError,
    RetrievalIndexError,
    ToolExecutionError,
)
from agentic_rag.logtext import safe_log_text
from agentic_rag.models import ToolSchema
from agentic_rag.retrieval.citations import CitationLog
from agentic_rag.retrieval.format import NO_RESULTS_MESSAGE, format_hits
from agentic_rag.retrieval.search import search
from agentic_rag.store import ReadableStore
from agentic_rag.text import clean_text
from agentic_rag.tools.registry import (
    EMBEDDING_UNAVAILABLE_MESSAGE,
    INDEX_UNAVAILABLE_MESSAGE,
    ToolFunction,
)

logger = logging.getLogger(__name__)

SEARCH_LIMIT_MESSAGE_TEMPLATE = (
    "Search limit reached: {limit} searches were already used for this question. "
    "Answer from the passages already retrieved, or say that the documents do not "
    "contain the answer."
)


class SearchBudget:
    """Tracks how many searches have been used for the current question."""

    def __init__(self, limit: int) -> None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        self._limit = limit
        self._used = 0

    @property
    def limit(self) -> int:
        """Maximum number of searches allowed per question."""
        return self._limit

    @property
    def used(self) -> int:
        """Number of searches consumed so far for this question."""
        return self._used

    @property
    def remaining(self) -> int:
        """Number of searches remaining for this question."""
        return self._limit - self._used

    def try_consume(self) -> bool:
        """Consume one search if budget remains; return True if consumed."""
        if self._used < self._limit:
            self._used += 1
            return True
        return False

    def reset(self) -> None:
        """Reset used count to zero for a new question."""
        self._used = 0


def build_search_documents_tool(
    settings: Settings,
    embedder: EmbeddingClient,
    store: ReadableStore,
    budget: SearchBudget,
    citations: CitationLog,
) -> tuple[ToolSchema, ToolFunction]:
    """Build the schema and handler for the ``search_documents`` tool."""
    schema = ToolSchema(
        name="search_documents",
        description=(
            "Search the user's documents for passages relevant to a query. "
            "Use this when the question needs information from the user's documents. "
            "If the returned passages do not answer the question, you may search again "
            "with a reworded query."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_QUERY_CHARS,
                },
                "top_k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": settings.top_k,
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    )

    def _handle_search(arguments: dict[str, Any]) -> str:
        raw_query = arguments["query"]
        cleaned = " ".join(clean_text(raw_query, MAX_QUERY_CHARS).split())
        if not cleaned:
            raise InvalidArgumentsError("query must not be blank")

        sanitized_query = safe_log_text(cleaned, max_chars=MAX_QUERY_CHARS)
        start = time.monotonic()

        if not budget.try_consume():
            duration_ms = int((time.monotonic() - start) * 1000)
            logger.warning(
                "search n=%s/%s query='%s' hits=%s duration_ms=%s outcome=%s",
                budget.used,
                budget.limit,
                sanitized_query,
                0,
                duration_ms,
                "limit",
            )
            return SEARCH_LIMIT_MESSAGE_TEMPLATE.format(limit=budget.limit)

        # JSON-schema "integer" also accepts 2.0, and a float cannot slice the result array,
        # so normalise to int before it reaches the store.
        effective_top_k = min(int(arguments.get("top_k", settings.top_k)), settings.top_k)

        try:
            hits = search(
                cleaned,
                embedder,
                store,
                top_k=effective_top_k,
                min_score=None,
            )
        except RetrievalIndexError as exc:
            duration_ms = int((time.monotonic() - start) * 1000)
            logger.warning(
                "search n=%s/%s query='%s' hits=%s duration_ms=%s outcome=%s error=%s",
                budget.used,
                budget.limit,
                sanitized_query,
                0,
                duration_ms,
                "error",
                type(exc).__name__,
            )
            raise ToolExecutionError(INDEX_UNAVAILABLE_MESSAGE) from exc
        except EmbeddingError as exc:
            duration_ms = int((time.monotonic() - start) * 1000)
            logger.warning(
                "search n=%s/%s query='%s' hits=%s duration_ms=%s outcome=%s error=%s",
                budget.used,
                budget.limit,
                sanitized_query,
                0,
                duration_ms,
                "error",
                type(exc).__name__,
            )
            raise ToolExecutionError(EMBEDDING_UNAVAILABLE_MESSAGE) from exc

        duration_ms = int((time.monotonic() - start) * 1000)
        if not hits:
            logger.warning(
                "search n=%s/%s query='%s' hits=%s duration_ms=%s outcome=%s",
                budget.used,
                budget.limit,
                sanitized_query,
                0,
                duration_ms,
                "no_hits",
            )
            return NO_RESULTS_MESSAGE

        citations.record(hits)
        logger.info(
            "search n=%s/%s query='%s' hits=%s duration_ms=%s outcome=%s",
            budget.used,
            budget.limit,
            sanitized_query,
            len(hits),
            duration_ms,
            "hits",
        )
        return format_hits(hits, settings.max_chunk_chars)

    return schema, _handle_search
