"""Load text, Markdown, and PDF documents from the corpus."""

from __future__ import annotations

import io
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from agentic_rag.config import Settings
from agentic_rag.errors import IngestError
from agentic_rag.ingest.discover import SUPPORTED_SUFFIXES
from agentic_rag.logtext import safe_log_text

logger = logging.getLogger(__name__)

BINARY_SNIFF_BYTES = 8192
BINARY_REPLACEMENT_RATIO = 0.3
ABSOLUTE_PATH_LABEL = "<absolute path>"


class DocumentError(IngestError):
    """An IngestError for one document: the message is ``"<source>: <reason>"``.

    ``reason`` is kept separately so ``SkippedFile.reason`` is the fixed wording only. ``source``
    keeps the raw name (odd characters included); only the message is sanitized, so a caller that
    logs ``str(exc)`` cannot be fooled by a newline in a file name.
    """

    def __init__(self, source: str, reason: str) -> None:
        # Both values go in ``args`` so the exception can be copied and pickled.
        super().__init__(source, reason)
        self.source = source
        self.reason = reason

    def __str__(self) -> str:
        return f"{safe_log_text(self.source)}: {self.reason}"


@dataclass(frozen=True)
class Page:
    """A single page (or whole text file when number is None) of a loaded document."""

    number: int | None
    text: str


@dataclass(frozen=True)
class LoadedDocument:
    """A document loaded from the corpus with its extracted pages."""

    source: str
    pages: tuple[Page, ...]


@dataclass(frozen=True)
class SkippedFile:
    """Record of a corpus file that could not be loaded."""

    source: str
    reason: str


def _is_absolute(relative_path: Path) -> bool:
    """True for an absolute path or one with a drive or root (``C:foo``, ``\\foo``, UNC)."""
    return relative_path.is_absolute() or bool(relative_path.anchor)


def _display_source(relative_path: Path) -> str:
    """Return the name used in messages: the relative path, never an absolute host path."""
    if _is_absolute(relative_path):
        return ABSOLUTE_PATH_LABEL
    return relative_path.as_posix()


def _read_bounded(path: Path, source: str, max_bytes: int) -> bytes:
    """Read a regular file, refusing one larger than *max_bytes*.

    The size is checked first (cheap refusal), and the read itself is capped at one byte more
    than the limit, so a file that grows after the check is still never read without bound.
    """
    try:
        if not path.is_file():
            raise DocumentError(source, "file could not be read")
        if path.stat().st_size > max_bytes:
            raise DocumentError(source, "file is too large")
        with path.open("rb") as handle:
            raw = handle.read(max_bytes + 1)
    except OSError as exc:
        raise DocumentError(source, "file could not be read") from exc
    if len(raw) > max_bytes:
        raise DocumentError(source, "file is too large")
    return raw


def _load_text_file(path: Path, source: str, max_bytes: int) -> LoadedDocument:
    """Load a UTF-8 text or Markdown file, rejecting binary, oversized, or empty files."""
    raw = _read_bounded(path, source, max_bytes)

    if b"\x00" in raw[:BINARY_SNIFF_BYTES]:
        raise DocumentError(source, "file is not text")

    text = raw.decode("utf-8", errors="replace")
    if text.startswith("\ufeff"):
        text = text[1:]

    if text and (text.count("\ufffd") / len(text)) > BINARY_REPLACEMENT_RATIO:
        raise DocumentError(source, "file is not text")

    if not text.strip():
        raise DocumentError(source, "file is empty")

    return LoadedDocument(source=source, pages=(Page(number=None, text=text),))


def _load_pdf_file(path: Path, source: str, max_bytes: int, max_pages: int) -> LoadedDocument:
    """Load a PDF file, extracting non-empty pages with 1-based page numbers."""
    raw = _read_bounded(path, source, max_bytes)

    # pypdf can raise exceptions other than PyPdfError (KeyError, ValueError, ...) on broken
    # PDFs. Only the pypdf calls sit inside these narrow try blocks, so every malformed PDF maps
    # to IngestError and the run goes on. The raw exception text is never copied into a message.
    try:
        reader = PdfReader(io.BytesIO(raw))
        encrypted = bool(reader.is_encrypted)
        # Whether pypdf can give the page count of an encrypted file is unverified: skip it.
        num_pages = 0 if encrypted else len(reader.pages)
    except Exception as exc:  # untrusted parser: any failure is a fixed IngestError
        raise DocumentError(source, "pdf could not be read") from exc

    # Policy (spec 06): any PDF with an /Encrypt entry is refused. pypdf keeps ``is_encrypted`` True
    # even after it opens an owner-password-only file with the empty password, so such a
    # permission-restricted but readable PDF is also skipped. Accepted: simple and predictable.
    if encrypted:
        raise DocumentError(source, "pdf is encrypted")
    if num_pages > max_pages:
        raise DocumentError(source, "too many pages")

    pages: list[Page] = []
    try:
        for number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(Page(number=number, text=text))
    except Exception as exc:  # untrusted parser: any failure is a fixed IngestError
        raise DocumentError(source, "pdf could not be read") from exc

    if not pages:
        raise DocumentError(source, "pdf has no extractable text")

    return LoadedDocument(source=source, pages=tuple(pages))


def load_document(corpus_root: Path, relative_path: Path, settings: Settings) -> LoadedDocument:
    """Load a single document at *relative_path* inside *corpus_root*."""
    source = _display_source(relative_path)
    if _is_absolute(relative_path):
        # Refuse before touching the file system: an absolute path would replace the root.
        raise DocumentError(source, "path is outside the corpus")

    try:
        resolved_root = corpus_root.resolve(strict=True)
        lexical_path = resolved_root / relative_path
        resolved_path = lexical_path.resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        # RuntimeError: symlink loop on POSIX before Python 3.13. ValueError: embedded NUL.
        raise DocumentError(source, "file could not be read") from exc

    if not resolved_path.is_relative_to(resolved_root):
        raise DocumentError(source, "path is outside the corpus")

    # Defense in depth: apply the same rules as discover_files, in case the caller's list did not
    # come from it or a file was swapped for a link after discovery.
    if os.path.normcase(os.path.normpath(lexical_path)) != os.path.normcase(str(resolved_path)):
        raise DocumentError(source, "path is a link")

    parts = resolved_path.relative_to(resolved_root).parts
    if any(part.startswith(".") for part in parts):
        raise DocumentError(source, "unsupported file type")
    if os.name == "nt" and any(":" in part for part in parts):  # NTFS alternate data stream
        raise DocumentError(source, "unsupported file type")
    suffix = resolved_path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise DocumentError(source, "unsupported file type")

    if suffix == ".pdf":
        return _load_pdf_file(
            resolved_path,
            source,
            settings.max_ingest_file_bytes,
            settings.max_pdf_pages,
        )
    return _load_text_file(resolved_path, source, settings.max_ingest_file_bytes)


def load_corpus(
    corpus_root: Path,
    files: Sequence[Path],
    settings: Settings,
) -> tuple[list[LoadedDocument], list[SkippedFile]]:
    """Load all *files* from *corpus_root*, turning per-file IngestError into SkippedFile."""
    loaded: list[LoadedDocument] = []
    skipped: list[SkippedFile] = []

    for rel_path in files:
        source = _display_source(rel_path)
        try:
            doc = load_document(corpus_root, rel_path, settings)
        except IngestError as exc:
            reason = exc.reason if isinstance(exc, DocumentError) else str(exc)
            logger.warning("Skipping %s: %s", safe_log_text(source), safe_log_text(reason))
            skipped.append(SkippedFile(source=source, reason=reason))
        else:
            loaded.append(doc)

    return loaded, skipped
