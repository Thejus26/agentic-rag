"""Vector search over a read-only document store."""

from __future__ import annotations

import logging
import math
import time

from agentic_rag.embeddings import EmbeddingClient
from agentic_rag.errors import EmbeddingError, RetrievalIndexError
from agentic_rag.models import SearchHit
from agentic_rag.store import ReadableStore

logger = logging.getLogger(__name__)


def search(
    query: str,
    embedder: EmbeddingClient,
    store: ReadableStore,
    *,
    top_k: int,
    min_score: float | None = None,
) -> list[SearchHit]:
    """Embed ``query`` and return up to ``top_k`` hits from ``store``.

    Raises ``ValueError`` for blank queries, ``top_k < 1`` or a NaN ``min_score``,
    ``RetrievalIndexError`` if the embedder model does not match the index, and
    ``EmbeddingError`` if the embedder does not return exactly one vector.
    """
    if not query.strip():
        raise ValueError("query must not be blank")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    # NaN compares false with everything, so it would silently drop every hit.
    if min_score is not None and math.isnan(min_score):
        raise ValueError("min_score must not be NaN")
    if embedder.model_name != store.metadata.embedding_model:
        raise RetrievalIndexError("the index was built with a different embedding model")

    start = time.perf_counter()
    vectors = embedder.embed([query])
    if len(vectors) != 1:
        raise EmbeddingError("the embedder returned an unexpected number of vectors")
    hits = store.query(vectors[0], top_k)
    if min_score is not None:
        hits = [hit for hit in hits if hit.score >= min_score]
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    best_score = f"{hits[0].score:.4f}" if hits else "none"
    logger.debug(
        "search completed: hits=%d best_score=%s duration_ms=%.2f",
        len(hits),
        best_score,
        elapsed_ms,
    )
    return hits
