"""Discover supported documents inside a corpus folder."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from agentic_rag.errors import IngestError
from agentic_rag.logtext import safe_log_text

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES: frozenset[str] = frozenset({".pdf", ".txt", ".md"})


def _is_link(lexical: Path, resolved: Path) -> bool:
    """Return True when lexical and resolved paths differ (symlinks or junctions)."""
    return os.path.normcase(str(resolved)) != os.path.normcase(str(lexical))


def discover_files(corpus_root: Path) -> list[Path]:
    """Return sorted corpus-relative paths for supported files under *corpus_root*."""
    try:
        resolved_root = corpus_root.resolve(strict=True)
    except (OSError, RuntimeError) as exc:  # RuntimeError: symlink loop on POSIX, Python < 3.13
        raise IngestError("corpus folder not found") from exc

    if not resolved_root.is_dir():
        raise IngestError("corpus folder not found")

    found: list[Path] = []

    for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        current_dir = Path(dirpath)

        # Prune hidden directories and links before descending.
        kept_dirs: list[str] = []
        for dirname in dirnames:
            if dirname.startswith("."):
                continue
            lexical_dir = current_dir / dirname
            try:
                resolved_dir = lexical_dir.resolve(strict=True)
            except (OSError, RuntimeError):
                logger.warning(
                    "Skipping unreadable directory %s",
                    safe_log_text(lexical_dir.relative_to(resolved_root).as_posix()),
                )
                continue

            if not resolved_dir.is_relative_to(resolved_root):
                logger.warning(
                    "Skipping link pointing outside corpus: %s",
                    safe_log_text(lexical_dir.relative_to(resolved_root).as_posix()),
                )
                continue

            if _is_link(lexical_dir, resolved_dir):
                logger.debug(
                    "Skipping link inside corpus: %s",
                    safe_log_text(lexical_dir.relative_to(resolved_root).as_posix()),
                )
                continue

            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        for filename in filenames:
            if filename.startswith("."):
                continue
            lexical_file = current_dir / filename
            if lexical_file.suffix.lower() not in SUPPORTED_SUFFIXES:
                continue

            try:
                resolved_file = lexical_file.resolve(strict=True)
            except (OSError, RuntimeError):
                logger.warning(
                    "Skipping unreadable file %s",
                    safe_log_text(lexical_file.relative_to(resolved_root).as_posix()),
                )
                continue

            if not resolved_file.is_relative_to(resolved_root):
                logger.warning(
                    "Skipping link pointing outside corpus: %s",
                    safe_log_text(lexical_file.relative_to(resolved_root).as_posix()),
                )
                continue

            if _is_link(lexical_file, resolved_file):
                logger.debug(
                    "Skipping link inside corpus: %s",
                    safe_log_text(lexical_file.relative_to(resolved_root).as_posix()),
                )
                continue

            found.append(lexical_file.relative_to(resolved_root))

    found.sort(key=lambda p: p.as_posix())
    return found
