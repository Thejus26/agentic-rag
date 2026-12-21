"""SQLite + NumPy vector store for persisting and querying document chunks."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from agentic_rag.errors import IngestError, RetrievalIndexError
from agentic_rag.models import Chunk, SearchHit

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
INDEX_DB_NAME = "index.db"
INDEX_JOURNAL_NAME = f"{INDEX_DB_NAME}-journal"
# Every file name this store may own. ``replace=True`` deletes only these names.
INDEX_FILE_NAMES: tuple[str, ...] = (INDEX_DB_NAME, INDEX_JOURNAL_NAME)

# Messages shown to the user (spec 09 requirements 8, 9 and 12). They name the field, never a
# path or a value.
MSG_NOT_FOUND = "the document index was not found, run scripts/ingest.py"
MSG_UNREADABLE = "the document index is unreadable"
MSG_EMPTY = "the document index is empty"
MSG_MODEL = "the index was built with a different embedding model"
MSG_DIMENSION = "the index was built with a different vector size"
MSG_CHUNK_SETTINGS = "the index was built with different chunk settings"
MSG_FORMAT = "the index format is not supported"
MSG_QUERY_SIZE = "vector size does not match the index"
MSG_EXISTS = "the index already exists"
MSG_OTHER_FILES = "the index folder contains other files"

_FLOAT32_LE = np.dtype("<f4")
# Scores are rounded so identical vectors that differ by one ulp across BLAS rows still tie
# and fall back to the chunk-ID order.
_SCORE_DECIMALS = 12
_META_KEYS = ("schema_version", "embedding_model", "dimension", "chunk_size", "chunk_overlap")


@dataclass(frozen=True)
class IndexMetadata:
    """Metadata describing how a vector index was built.

    ``schema_version`` is not validated here: a stored index may carry an unknown version, which
    ``open_store`` reports as "format not supported". ``create_store`` rejects it for new indexes.
    """

    embedding_model: str
    dimension: int
    chunk_size: int
    chunk_overlap: int
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.embedding_model.strip():
            raise ValueError("embedding_model must not be empty")
        if self.dimension < 1:
            raise ValueError("dimension must be >= 1")
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")


class ReadableStore(Protocol):
    """Read-only interface for querying a vector index."""

    @property
    def metadata(self) -> IndexMetadata: ...

    def query(self, vector: Sequence[float], top_k: int) -> list[SearchHit]: ...

    def count(self) -> int: ...


class VectorStore(ReadableStore, Protocol):
    """Writable interface for building and persisting a vector index."""

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None: ...

    def save(self) -> None: ...


def _unit_rows(matrix: NDArray[np.float32]) -> NDArray[np.float64]:
    """Return *matrix* as float64 with each row scaled to length 1 (zero rows stay zero).

    float64 avoids overflow and underflow when squaring float32 components.
    """
    wide = matrix.astype(np.float64)
    norms = np.linalg.norm(wide, axis=1)
    nonzero = norms > 0.0
    wide[nonzero] /= norms[nonzero][:, np.newaxis]
    wide.flags.writeable = False
    return wide


def _cosine_top_k(
    unit: NDArray[np.float64],
    chunks: Sequence[Chunk],
    vector: Sequence[float],
    top_k: int,
    dimension: int,
) -> list[SearchHit]:
    """Rank chunks by cosine similarity to *vector*, breaking ties by chunk ID ascending."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if len(vector) != dimension:
        raise RetrievalIndexError(MSG_QUERY_SIZE)
    q = np.array(vector, dtype=np.float64)
    if not np.all(np.isfinite(q)):
        raise ValueError("query vector contains non-finite values")
    if not chunks:
        return []

    q_norm = float(np.linalg.norm(q))
    scores: NDArray[np.float64]
    if q_norm == 0.0:
        scores = np.zeros(len(chunks), dtype=np.float64)
    else:
        cosine = np.clip(unit @ (q / q_norm), -1.0, 1.0)
        rounded = np.round(np.nan_to_num(cosine, nan=0.0), _SCORE_DECIMALS) + 0.0  # -0.0 -> 0.0
        scores = rounded.astype(np.float64)

    ids = np.array([chunk.id for chunk in chunks])
    order = np.lexsort((ids, -scores))[:top_k]
    return [SearchHit(chunk=chunks[int(i)], score=float(scores[i])) for i in order]


class _ReadableSqliteStore:
    """In-memory read-only view loaded from a SQLite vector index."""

    def __init__(
        self,
        metadata: IndexMetadata,
        chunks: tuple[Chunk, ...],
        unit: NDArray[np.float64],
    ) -> None:
        self._metadata = metadata
        self._chunks = chunks
        self._unit = unit

    @property
    def metadata(self) -> IndexMetadata:
        return self._metadata

    def count(self) -> int:
        return len(self._chunks)

    def query(self, vector: Sequence[float], top_k: int) -> list[SearchHit]:
        return _cosine_top_k(self._unit, self._chunks, vector, top_k, self._metadata.dimension)


class _SqliteVectorStore:
    """Writable vector store that persists chunks and float32 vectors to SQLite."""

    def __init__(self, db_path: Path, metadata: IndexMetadata) -> None:
        self._db_path = db_path
        self._metadata = metadata
        self._chunks: list[Chunk] = []
        self._vectors: list[NDArray[np.float32]] = []
        self._seen_ids: set[str] = set()

    @property
    def metadata(self) -> IndexMetadata:
        return self._metadata

    def count(self) -> int:
        return len(self._chunks)

    def _to_float32(self, vec: Sequence[float]) -> NDArray[np.float32]:
        """Validate one vector and return a private float32 copy."""
        if len(vec) != self._metadata.dimension:
            raise ValueError("vector length does not match index dimension")
        try:
            wide = np.array(vec, dtype=np.float64)
        except (TypeError, ValueError):
            raise ValueError("vector must contain only numbers") from None
        if not np.all(np.isfinite(wide)):
            raise ValueError("vector contains non-finite values")
        with np.errstate(over="ignore"):
            narrow = wide.astype(_FLOAT32_LE)  # always a fresh copy: no aliasing of caller data
        if not np.all(np.isfinite(narrow)):
            raise ValueError("vector value is too large")
        return narrow

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")

        batch_ids: set[str] = set()
        validated: list[NDArray[np.float32]] = []
        for chunk, vec in zip(chunks, vectors, strict=True):
            if chunk.id in self._seen_ids or chunk.id in batch_ids:
                raise IngestError("duplicate chunk id")
            batch_ids.add(chunk.id)
            validated.append(self._to_float32(vec))

        # Validation is finished: nothing above changed the store.
        self._chunks.extend(chunks)
        self._vectors.extend(validated)
        self._seen_ids.update(batch_ids)

    def query(self, vector: Sequence[float], top_k: int) -> list[SearchHit]:
        if self._vectors:
            unit = _unit_rows(np.vstack(self._vectors))
        else:
            unit = np.empty((0, self._metadata.dimension), dtype=np.float64)
        return _cosine_top_k(unit, self._chunks, vector, top_k, self._metadata.dimension)

    def save(self) -> None:
        meta = self._metadata
        meta_rows = [
            ("schema_version", str(meta.schema_version)),
            ("embedding_model", meta.embedding_model),
            ("dimension", str(meta.dimension)),
            ("chunk_size", str(meta.chunk_size)),
            ("chunk_overlap", str(meta.chunk_overlap)),
        ]
        try:
            chunk_rows = [
                (chunk.id, chunk.source, chunk.page, chunk.index, chunk.text, vec.tobytes())
                for chunk, vec in zip(self._chunks, self._vectors, strict=True)
            ]
            conn = sqlite3.connect(self._db_path)
            try:
                with conn:  # rows go in one transaction (table creation runs just before it)
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS index_meta "
                        "(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
                    )
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS chunks ("
                        "id TEXT PRIMARY KEY, source TEXT NOT NULL, page INTEGER, "
                        "chunk_index INTEGER NOT NULL, text TEXT NOT NULL, "
                        "embedding BLOB NOT NULL)"
                    )
                    conn.execute("DELETE FROM index_meta")
                    conn.execute("DELETE FROM chunks")
                    conn.executemany("INSERT INTO index_meta (key, value) VALUES (?, ?)", meta_rows)
                    conn.executemany(
                        "INSERT INTO chunks (id, source, page, chunk_index, text, embedding) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        chunk_rows,
                    )
            finally:
                conn.close()
        except (sqlite3.Error, OSError, UnicodeError) as exc:
            # Log only the class: the message can hold a host path or document text.
            logger.warning("Failed to save index (%s)", type(exc).__name__)
            raise RetrievalIndexError("failed to save the document index") from None


def holds_only_index_files(folder: Path) -> bool:
    """Return True if *folder* is a directory holding nothing but known index files.

    An empty folder counts. A missing path, a plain file, an unreadable folder, a stray file
    or a subfolder all return False, so callers refuse instead of touching it.
    """
    try:
        if not folder.is_dir():
            return False
        return all(
            entry.name in INDEX_FILE_NAMES and not entry.is_dir() for entry in folder.iterdir()
        )
    except OSError:
        return False


def remove_index_dir(index_dir: Path) -> None:
    """Safely remove *index_dir* if it exists and holds only known index files.

    Raises ``RetrievalIndexError(MSG_OTHER_FILES)`` without deleting anything if any
    unexpected file or subdirectory is present.
    """
    if not index_dir.exists():
        return
    try:
        # Check everything first so a refusal deletes nothing.
        if not holds_only_index_files(index_dir):
            raise RetrievalIndexError(MSG_OTHER_FILES)
        # Journal first, index file last: if a delete fails (for example an antivirus
        # lock) the main index file is still in place.
        for name in reversed(INDEX_FILE_NAMES):
            target = index_dir / name
            if target.exists():
                target.unlink()
        index_dir.rmdir()
    except OSError as exc:
        logger.warning("Failed to remove the index folder (%s)", type(exc).__name__)
        raise RetrievalIndexError("failed to remove the index folder") from None


def create_store(
    index_dir: Path,
    metadata: IndexMetadata,
    *,
    replace: bool = False,
) -> VectorStore:
    """Create an empty writable index in *index_dir*, optionally replacing an existing one.

    ``replace=True`` deletes the old index immediately, before ``save()`` runs; the indexer
    (spec 10) builds in a temporary folder so a crash never leaves the live index half replaced.
    """
    if metadata.schema_version != SCHEMA_VERSION:
        raise ValueError("schema_version must be the current SCHEMA_VERSION")

    db_path = index_dir / INDEX_DB_NAME
    try:
        if index_dir.exists():
            if not replace:
                if db_path.exists():
                    raise RetrievalIndexError(MSG_EXISTS)
            else:
                remove_index_dir(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.warning("Failed to prepare the index folder (%s)", type(exc).__name__)
        raise RetrievalIndexError("failed to prepare the index folder") from None
    return _SqliteVectorStore(db_path=db_path, metadata=metadata)


def _refuse(message: str, reason: str) -> RetrievalIndexError:
    """Log one WARNING for a refused index and return the error to raise."""
    logger.warning("Refusing index: %s", reason)
    return RetrievalIndexError(message)


def _read_metadata(conn: sqlite3.Connection, expected: IndexMetadata) -> IndexMetadata:
    """Read the stored metadata, checking the format version before anything else."""
    meta_map = dict(conn.execute("SELECT key, value FROM index_meta").fetchall())
    if not set(_META_KEYS).issubset(meta_map):
        raise _refuse(MSG_UNREADABLE, "missing metadata")
    try:
        version = int(meta_map["schema_version"])
    except (TypeError, ValueError, OverflowError):
        raise _refuse(MSG_UNREADABLE, "corrupt metadata") from None
    if version != SCHEMA_VERSION or version != expected.schema_version:
        raise _refuse(MSG_FORMAT, "unsupported schema_version")
    model = meta_map["embedding_model"]
    try:
        if not isinstance(model, str):
            raise ValueError("embedding_model is not text")
        return IndexMetadata(
            embedding_model=model,
            dimension=int(meta_map["dimension"]),
            chunk_size=int(meta_map["chunk_size"]),
            chunk_overlap=int(meta_map["chunk_overlap"]),
            schema_version=version,
        )
    except (TypeError, ValueError, OverflowError):
        raise _refuse(MSG_UNREADABLE, "corrupt metadata") from None


def _load_rows(
    conn: sqlite3.Connection, stored: IndexMetadata
) -> tuple[tuple[Chunk, ...], NDArray[np.float32]]:
    """Read every chunk row and its vector, refusing any row that is not well formed."""
    rows = conn.execute(
        "SELECT id, source, page, chunk_index, text, embedding FROM chunks ORDER BY id"
    ).fetchall()
    if not rows:
        raise _refuse(MSG_EMPTY, "empty")
    chunks: list[Chunk] = []
    matrix = np.empty((len(rows), stored.dimension), dtype=_FLOAT32_LE)
    for position, (chunk_id, source, page, chunk_index, text, blob) in enumerate(rows):
        if not isinstance(blob, bytes) or len(blob) != stored.dimension * _FLOAT32_LE.itemsize:
            raise _refuse(MSG_UNREADABLE, "invalid embedding size")
        vec = np.frombuffer(blob, dtype=_FLOAT32_LE)
        if not np.all(np.isfinite(vec)):
            raise _refuse(MSG_UNREADABLE, "non-finite embedding")
        matrix[position] = vec
        # SQLite columns are dynamically typed, so a damaged row can hold any type (a BLOB id,
        # a REAL page). Accept only the exact types this store writes.
        if not (
            isinstance(chunk_id, str)
            and isinstance(source, str)
            and isinstance(text, str)
            and type(chunk_index) is int
            and (page is None or type(page) is int)
        ):
            raise _refuse(MSG_UNREADABLE, "invalid chunk row")
        try:
            chunks.append(
                Chunk(id=chunk_id, source=source, page=page, index=chunk_index, text=text)
            )
        except ValueError:  # Chunk rejected the values (empty text, bad page, bad source)
            raise _refuse(MSG_UNREADABLE, "invalid chunk row") from None
    return tuple(chunks), matrix


def open_store(index_dir: Path, expected: IndexMetadata) -> ReadableStore:
    """Open an existing index read-only and check it against *expected*.

    Checks run cheapest first and rows are read only after every setting has matched. The format
    version is checked first because an unknown format cannot be interpreted safely.
    """
    if not index_dir.is_dir():
        raise _refuse(MSG_NOT_FOUND, "missing folder")

    db_path = index_dir / INDEX_DB_NAME
    if db_path.is_symlink() or not db_path.is_file():
        raise _refuse(MSG_UNREADABLE, "missing index file")

    try:
        # as_uri() percent-encodes the path, so '#', '?' and '%' cannot change the URI meaning.
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    except (sqlite3.Error, OSError) as exc:
        raise _refuse(MSG_UNREADABLE, f"cannot open ({type(exc).__name__})") from None

    try:
        stored = _read_metadata(conn, expected)
        (count,) = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        if count == 0:
            raise _refuse(MSG_EMPTY, "empty")
        if stored.embedding_model != expected.embedding_model:
            raise _refuse(MSG_MODEL, "embedding_model mismatch")
        if stored.dimension != expected.dimension:
            raise _refuse(MSG_DIMENSION, "dimension mismatch")
        if (
            stored.chunk_size != expected.chunk_size
            or stored.chunk_overlap != expected.chunk_overlap
        ):
            raise _refuse(MSG_CHUNK_SETTINGS, "chunk settings mismatch")
        chunks, matrix = _load_rows(conn, stored)
    except sqlite3.Error as exc:
        raise _refuse(MSG_UNREADABLE, f"corrupt ({type(exc).__name__})") from None
    finally:
        conn.close()

    logger.info("Opened index with %d chunks (%s)", len(chunks), stored.embedding_model)
    return _ReadableSqliteStore(metadata=stored, chunks=chunks, unit=_unit_rows(matrix))
