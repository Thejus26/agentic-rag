"""Track retrieved chunks so citations can only reference seen passages."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from agentic_rag.models import Citation, SearchHit

_REFUSAL_MESSAGE = "citation refused: nothing from that source was retrieved in this run"
# The name class excludes "[" so a match can never span a nested bracket: this keeps
# "see [note [a.txt]" pointing at "a.txt" and makes the scan linear on hostile input.
# Page digits are bounded because int() rejects very long digit strings. A model that copies
# the passage label verbatim ("a.txt, page 3, chunk 0") is tolerated: the chunk part is dropped.
# Some models cite with CJK brackets, so both pairs are matched. The text is not rewritten: a
# file name may itself contain the CJK pair, as in "[\u3010draft\u3011notes.pdf]".
_TAIL = (
    r"\.(?:pdf|txt|md))"
    r"(?:\s*,\s*page\s+(\d{1,6}))?"
    r"(?:\s*,\s*chunk\s+\d{1,6})*\s*"
)
# A whole bracket: group 1 or 4 is its content, which must end like a citation. Each alternative
# opens two groups (content, then name) because _TAIL closes the name group.
_CITED_REF_RE = re.compile(
    r"\[(([^\[\]\r\n]+?" + _TAIL + r")\]"
    "|\u3010" + r"(([^\[\]\u3010\u3011\r\n]+?" + _TAIL + ")\u3011",
    re.IGNORECASE,
)
# One source inside that content. Some models put several in one bracket ("a.md, b.md"), so a
# "," or ";" after a known extension ends a source. Any other comma belongs to the file name.
_SOURCE_RE = re.compile(r"([^\r\n]+?" + _TAIL + r"(?:[,;]|$)", re.IGNORECASE)
# Invisible characters some models put before a file name, and the hyphens they use for "-".
_INVISIBLE = str.maketrans({"\u200b": None, "\u2060": None, "\ufeff": None})
_HYPHENS = str.maketrans({"\u2010": "-", "\u2011": "-"})


@dataclass(frozen=True)
class CitedRef:
    """A source reference extracted from an assistant answer."""

    source: str
    page: int | None


def find_cited_refs(answer: str) -> tuple[CitedRef, ...]:
    """Return ordered, de-duplicated ``CitedRef`` entries found in ``answer``."""
    seen: set[CitedRef] = set()
    refs: list[CitedRef] = []
    for bracket in _CITED_REF_RE.finditer(answer.translate(_INVISIBLE)):
        content = bracket.group(1) or bracket.group(4)
        for match in _SOURCE_RE.finditer(content):
            source = match.group(1).translate(_HYPHENS).strip()
            page_str = match.group(2)
            page = int(page_str) if page_str is not None else None
            ref = CitedRef(source=source, page=page)
            if ref not in seen:
                seen.add(ref)
                refs.append(ref)
    return tuple(refs)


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

    def was_retrieved(self, source: str, page: int | None = None) -> bool:
        """Return whether ``source`` (and optional ``page``) was retrieved in this run."""
        for hit in self._hits.values():
            if hit.chunk.source != source:
                continue
            if page is None or hit.chunk.page == page:
                return True
        return False

    def reset(self) -> None:
        """Clear all recorded hits."""
        self._hits.clear()

    def __len__(self) -> int:
        return len(self._hits)
