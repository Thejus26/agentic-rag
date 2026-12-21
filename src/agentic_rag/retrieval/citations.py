"""Track retrieved chunks so citations can only reference seen passages."""

from __future__ import annotations

from collections.abc import Iterable

from agentic_rag.models import Citation, SearchHit

_REFUSAL_MESSAGE = "citation refused: nothing from that source was retrieved in this run"


class CitationLog:
    """Ordered log of retrieved chunks for the current run."""

    def __init__(self) -> None:
        self._hits: dict[str, SearchHit] = {}

    def record(self, hits: Iterable[SearchHit]) -> None:
        """Record retrieved ``hits``, keeping best score and first-seen order."""
        for hit in hits:
            chunk_id = hit.chunk.id
            existing = self._hits.get(chunk_id)
            if existing is None or hit.score > existing.score:
                self._hits[chunk_id] = hit

    def cite_chunk(self, chunk_id: str) -> Citation:
        """Return a ``Citation`` for ``chunk_id`` if retrieved in this run."""
        hit = self._hits.get(chunk_id)
        if hit is None:
            raise ValueError(_REFUSAL_MESSAGE)
        return Citation(
            source=hit.chunk.source,
            page=hit.chunk.page,
            chunk_id=hit.chunk.id,
        )

    def cite_source(self, source: str, page: int | None = None) -> Citation:
        """Return a ``Citation`` for the best-scoring chunk from ``source``."""
        best: SearchHit | None = None
        for hit in self._hits.values():
            if hit.chunk.source != source:
                continue
            if page is not None and hit.chunk.page != page:
                continue
            if best is None or hit.score > best.score:
                best = hit
        if best is None:
            raise ValueError(_REFUSAL_MESSAGE)
        return Citation(
            source=best.chunk.source,
            page=best.chunk.page,
            chunk_id=best.chunk.id,
        )

    def citations(self) -> tuple[Citation, ...]:
        """Return all recorded citations in first-retrieved order."""
        return tuple(
            Citation(
                source=hit.chunk.source,
                page=hit.chunk.page,
                chunk_id=hit.chunk.id,
            )
            for hit in self._hits.values()
        )

    def reset(self) -> None:
        """Clear all recorded hits."""
        self._hits.clear()

    def __len__(self) -> int:
        return len(self._hits)
