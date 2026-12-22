"""Corpus indexer: discover, load, chunk, clean, embed, and atomically swap the vector index."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from agentic_rag.config import Settings
from agentic_rag.embeddings import EmbeddingClient
from agentic_rag.errors import IngestError, RetrievalIndexError
from agentic_rag.ingest.chunker import chunk_text
from agentic_rag.ingest.discover import discover_files
from agentic_rag.ingest.loaders import LoadedDocument, SkippedFile, load_corpus
from agentic_rag.logtext import safe_log_text
from agentic_rag.models import Chunk
from agentic_rag.store import (
    INDEX_DB_NAME,
    SCHEMA_VERSION,
    IndexMetadata,
    create_store,
    holds_only_index_files,
    remove_index_dir,
)
from agentic_rag.text import clean_text

logger = logging.getLogger(__name__)

BUILDING_SUFFIX = ".building"
ASIDE_SUFFIX = ".old"

MSG_NO_DOCUMENTS = "no documents could be indexed"
MSG_BUILDING_OTHER_FILES = "temporary index folder contains other files"
MSG_ASIDE_OTHER_FILES = "old index folder contains other files"
MSG_INDEX_OTHER_FILES = "the index folder contains other files"
MSG_REPLACE_FAILED = "could not replace the index"
MSG_CLEANUP_FAILED = "could not remove a leftover temporary index folder"
REASON_NO_TEXT = "no text after cleaning"


@dataclass(frozen=True)
class IngestReport:
    """Summary of one corpus ingest run."""

    files_indexed: tuple[str, ...]
    files_skipped: tuple[SkippedFile, ...]
    chunk_count: int
    embedding_model: str


def _sibling_dir(index_dir: Path, suffix: str) -> Path:
    return index_dir.with_name(f"{index_dir.name}{suffix}")


def _validate_index_folders(index_dir: Path, aside_dir: Path, building_dir: Path) -> None:
    """Refuse, without touching anything, if a folder we may move or delete holds other files.

    This runs before any cleanup so that a refusal never leaves a half-done cleanup behind.
    """
    if aside_dir.exists() and not holds_only_index_files(aside_dir):
        raise IngestError(MSG_ASIDE_OTHER_FILES)
    if building_dir.exists() and not holds_only_index_files(building_dir):
        raise IngestError(MSG_BUILDING_OTHER_FILES)
    # The swap moves the whole folder aside and could not delete it afterwards.
    if index_dir.exists() and not holds_only_index_files(index_dir):
        raise IngestError(MSG_INDEX_OTHER_FILES)


def _has_index(folder: Path) -> bool:
    return (folder / INDEX_DB_NAME).is_file()


def _remove_stale_dir(folder: Path) -> None:
    """Remove a leftover index folder; a failed delete (lock, read-only) becomes IngestError."""
    try:
        remove_index_dir(folder)
    except RetrievalIndexError:
        raise IngestError(MSG_CLEANUP_FAILED) from None


def _settle_aside_dir(index_dir: Path, aside_dir: Path) -> None:
    """Handle an old-index folder left behind by an interrupted swap (folders already validated).

    If the live folder has no index, the run died between the two renames and the aside folder
    holds the only real copy: put it back before anything else can delete it. Otherwise the
    leftover is a stale backup (or empty) and can go.
    """
    if not aside_dir.exists():
        return
    if not _has_index(aside_dir) or _has_index(index_dir):
        _remove_stale_dir(aside_dir)
        return
    try:
        # An existing live folder here has no index.db, so it holds nothing worth keeping.
        remove_index_dir(index_dir)
        aside_dir.rename(index_dir)
    except (OSError, RetrievalIndexError):
        # remove_index_dir reports a failed delete as RetrievalIndexError, rename as OSError.
        raise IngestError(MSG_REPLACE_FAILED) from None
    logger.warning("Restored the previous index after an interrupted run")


def prepare_doc_chunks(doc: LoadedDocument, settings: Settings) -> list[Chunk]:
    """Return the cleaned chunks of one document, exactly as ingestion stores them."""
    next_index = 0
    chunks: list[Chunk] = []
    for page in doc.pages:
        raw_chunks = chunk_text(
            page.text,
            source=doc.source,
            page=page.number,
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
            start_index=next_index,
        )
        # Count raw chunks before dropping empty ones so chunk_index stays stable.
        next_index += len(raw_chunks)
        for raw in raw_chunks:
            cleaned = clean_text(raw.text, settings.chunk_size)
            if not cleaned:
                continue
            chunks.append(
                Chunk(
                    id=raw.id,
                    text=cleaned,
                    source=raw.source,
                    page=raw.page,
                    index=raw.index,
                )
            )
    return chunks


def _restore_aside_dir(index_dir: Path, aside_dir: Path) -> None:
    """Put the old index back after a failed swap; the next run retries if this fails."""
    if index_dir.exists() or not aside_dir.exists():
        return
    try:
        aside_dir.rename(index_dir)
    except OSError:
        logger.warning(
            "Failed to restore the previous index, it remains in %s", safe_log_text(aside_dir.name)
        )


def _swap_index_dirs(building_dir: Path, index_dir: Path, aside_dir: Path) -> None:
    # The restore decision looks at the disk, not at a flag: a Ctrl+C can land right after the
    # first rename returns and before any flag could be set. The aside folder was cleared at the
    # start of the run, so if it exists now, this swap put it there.
    try:
        if index_dir.exists():
            index_dir.rename(aside_dir)
        building_dir.rename(index_dir)
    except OSError:
        _restore_aside_dir(index_dir, aside_dir)
        raise IngestError(MSG_REPLACE_FAILED) from None
    except BaseException:
        # Ctrl+C or another unexpected error between the renames: restore, then let it propagate.
        _restore_aside_dir(index_dir, aside_dir)
        raise

    if aside_dir.exists():
        try:
            remove_index_dir(aside_dir)
        except RetrievalIndexError:
            logger.warning("Could not remove old index backup folder")


def ingest_corpus(settings: Settings, embedder: EmbeddingClient) -> IngestReport:
    """Build a fresh index from *settings.corpus_dir* and swap it into *settings.index_dir*."""
    building_dir = _sibling_dir(settings.index_dir, BUILDING_SUFFIX)
    aside_dir = _sibling_dir(settings.index_dir, ASIDE_SUFFIX)

    # Validate everything first, so a refusal deletes nothing and costs no embedding. Then settle
    # the aside folder before the building folder: after a crash between the two renames the old
    # index may exist only in aside_dir, and it must be back in place before anything else runs.
    _validate_index_folders(settings.index_dir, aside_dir, building_dir)
    _settle_aside_dir(settings.index_dir, aside_dir)
    _remove_stale_dir(building_dir)

    files = sorted(discover_files(settings.corpus_dir))
    loaded, skipped = load_corpus(settings.corpus_dir, files, settings)
    if not loaded:
        raise IngestError(MSG_NO_DOCUMENTS)

    metadata = IndexMetadata(
        embedding_model=embedder.model_name,
        dimension=embedder.dimension,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        schema_version=SCHEMA_VERSION,
    )

    files_indexed: list[str] = []
    total_chunks = 0

    try:
        store = create_store(building_dir, metadata, replace=False)
        for doc in loaded:
            doc_chunks = prepare_doc_chunks(doc, settings)
            if not doc_chunks:
                # Report it: otherwise a note that cleans to nothing silently vanishes.
                logger.warning("Skipping %s: %s", safe_log_text(doc.source), REASON_NO_TEXT)
                skipped.append(SkippedFile(source=doc.source, reason=REASON_NO_TEXT))
                continue
            vectors = embedder.embed([chunk.text for chunk in doc_chunks])
            store.add(doc_chunks, vectors)
            files_indexed.append(doc.source)
            total_chunks += len(doc_chunks)
            logger.info("Indexed %s (%d chunks)", safe_log_text(doc.source), len(doc_chunks))

        if total_chunks == 0:
            raise IngestError(MSG_NO_DOCUMENTS)

        store.save()
        _swap_index_dirs(building_dir, settings.index_dir, aside_dir)
    finally:
        if building_dir.exists():
            try:
                remove_index_dir(building_dir)
            except RetrievalIndexError:
                logger.warning("Could not clean up temporary index folder")

    logger.info(
        "Ingest complete: %d files indexed, %d skipped, %d chunks",
        len(files_indexed),
        len(skipped),
        total_chunks,
    )
    return IngestReport(
        files_indexed=tuple(files_indexed),
        files_skipped=tuple(skipped),
        chunk_count=total_chunks,
        embedding_model=embedder.model_name,
    )
