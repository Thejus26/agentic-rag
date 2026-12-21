"""Pure text chunking into overlapping fixed-size character windows."""

from __future__ import annotations

import hashlib

from agentic_rag.models import Chunk, _validate_relative_source


def make_chunk_id(source: str, page: int | None, index: int) -> str:
    """Return a deterministic 32-char lowercase hex SHA-256 ID for a chunk."""
    page_part = "-" if page is None else str(page)
    # surrogatepass: a path-derived source may hold a lone surrogate; plain UTF-8 would raise.
    payload = f"{source}\x00{page_part}\x00{index}".encode("utf-8", "surrogatepass")
    return hashlib.sha256(payload).hexdigest()[:32]


def chunk_text(
    text: str,
    *,
    source: str,
    page: int | None,
    chunk_size: int,
    overlap: int,
    start_index: int = 0,
) -> list[Chunk]:
    """Split text into overlapping character windows and return Chunk objects.

    Raises:
        ValueError: for invalid sizes, ``start_index``, ``source`` or ``page``. All arguments
            are checked up front, so blank text does not hide a bad ``source`` or ``page``.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            f"overlap must satisfy 0 <= overlap < chunk_size, got {overlap} and {chunk_size}"
        )
    if start_index < 0:
        raise ValueError(f"start_index must be >= 0, got {start_index}")
    _validate_relative_source(source)
    if page is not None and page < 1:
        raise ValueError("page must be >= 1 or None")

    if not text:
        return []

    step = chunk_size - overlap
    chunks: list[Chunk] = []
    pos = 0
    window_idx = 0
    length = len(text)

    while pos < length:
        end = min(pos + chunk_size, length)
        window = text[pos:end].strip()
        if window:
            index = start_index + window_idx
            chunks.append(
                Chunk(
                    id=make_chunk_id(source, page, index),
                    source=source,
                    page=page,
                    index=index,
                    text=window,
                )
            )
        if end == length:
            break
        pos += step
        window_idx += 1

    return chunks
