"""Tests for corpus file discovery."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from agentic_rag.errors import IngestError
from agentic_rag.ingest.discover import discover_files
from tests.conftest import Corpus
from tests.helpers import make_dir_link, make_file_link

DISCOVER_LOGGER = "agentic_rag.ingest.discover"


def _write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_discover_nested_supported_and_sorted(corpus: Corpus) -> None:
    """Nested supported files are found, unsupported ignored, and order is sorted and stable."""
    _write(corpus.root, "b.txt", "beta")
    _write(corpus.root, "sub/a.md", "alpha")
    _write(corpus.root, "sub/deep/c.PDF", "gamma")
    _write(corpus.root, "sub/ignore.csv", "1,2,3")
    _write(corpus.root, "no_ext", "plain")

    snap = corpus.snapshot()
    files = discover_files(corpus.root)
    again = discover_files(corpus.root)
    corpus.assert_unchanged(snap)

    posixes = [p.as_posix() for p in files]
    assert posixes == sorted(posixes)
    assert files == again
    assert "b.txt" in posixes
    assert "sub/a.md" in posixes
    assert "sub/deep/c.PDF" in posixes
    assert "sub/ignore.csv" not in posixes
    assert "no_ext" not in posixes
    assert all(not p.is_absolute() for p in files)


def test_discover_skips_hidden_entries(corpus: Corpus) -> None:
    """Dot-prefixed files and directories are skipped."""
    _write(corpus.root, ".hidden.txt", "secret")
    _write(corpus.root, ".git/config.md", "git")
    _write(corpus.root, "visible.md", "ok")

    snap = corpus.snapshot()
    files = discover_files(corpus.root)
    corpus.assert_unchanged(snap)

    posixes = [p.as_posix() for p in files]
    assert "visible.md" in posixes
    assert ".hidden.txt" not in posixes
    assert ".git/config.md" not in posixes


def test_discover_missing_root_raises(corpus: Corpus) -> None:
    """Missing corpus root raises IngestError."""
    snap = corpus.snapshot()
    with pytest.raises(IngestError, match="corpus folder not found"):
        discover_files(corpus.root / "does-not-exist")
    corpus.assert_unchanged(snap)


def test_discover_file_as_root_raises(corpus: Corpus) -> None:
    """Passing a file instead of a directory raises IngestError."""
    snap = corpus.snapshot()
    with pytest.raises(IngestError, match="corpus folder not found"):
        discover_files(corpus.root / "budget-q2.txt")
    corpus.assert_unchanged(snap)


def test_discover_ignores_sibling_corpus_evil(corpus: Corpus) -> None:
    """A sibling folder like corpus-evil is never read."""
    evil_dir = corpus.root.parent / f"{corpus.root.name}-evil"
    evil_dir.mkdir(exist_ok=True)
    (evil_dir / "evil.txt").write_text("evil", encoding="utf-8")
    _write(corpus.root, "good.txt", "good")

    snap = corpus.snapshot()
    files = discover_files(corpus.root)
    corpus.assert_unchanged(snap)

    posixes = [p.as_posix() for p in files]
    assert "good.txt" in posixes
    assert all("evil" not in p for p in posixes)


def test_discover_skips_link_to_sibling_corpus_evil(
    corpus: Corpus, caplog: pytest.LogCaptureFixture
) -> None:
    """US-1: a link inside corpus pointing at corpus-evil is skipped with a WARNING."""
    evil_dir = corpus.root.parent / f"{corpus.root.name}-evil"
    evil_dir.mkdir(exist_ok=True)
    (evil_dir / "evil.txt").write_text("evil", encoding="utf-8")
    _write(corpus.root, "good.txt", "good")
    make_dir_link(corpus.root / "evil_link", evil_dir)

    snap = corpus.snapshot()
    with caplog.at_level(logging.DEBUG, logger=DISCOVER_LOGGER):
        files = discover_files(corpus.root)
    corpus.assert_unchanged(snap)

    posixes = [p.as_posix() for p in files]
    assert "good.txt" in posixes
    assert all("evil" not in p for p in posixes)
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("evil_link" in r.getMessage() for r in warnings)
    assert corpus.outside.read_text(encoding="utf-8") == "TOP SECRET"


def test_discover_skips_directory_link_pointing_outside(
    corpus: Corpus, caplog: pytest.LogCaptureFixture
) -> None:
    """A symlink or junction to a folder outside the corpus is skipped with a WARNING."""
    elsewhere = corpus.tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "secret.txt").write_text("secret", encoding="utf-8")
    _write(corpus.root, "good.txt", "good")
    make_dir_link(corpus.root / "outside_link", elsewhere)

    snap = corpus.snapshot()
    with caplog.at_level(logging.DEBUG, logger=DISCOVER_LOGGER):
        files = discover_files(corpus.root)
    corpus.assert_unchanged(snap)

    posixes = [p.as_posix() for p in files]
    assert "good.txt" in posixes
    assert all(not p.startswith("outside_link") for p in posixes)
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("outside_link" in r.getMessage() for r in warnings)


def test_discover_skips_file_link_pointing_outside(
    corpus: Corpus, caplog: pytest.LogCaptureFixture
) -> None:
    """A file symlink to a file outside the corpus is skipped with a WARNING."""
    _write(corpus.root, "good.txt", "good")
    make_file_link(corpus.root / "leak.txt", corpus.outside)

    snap = corpus.snapshot()
    with caplog.at_level(logging.DEBUG, logger=DISCOVER_LOGGER):
        files = discover_files(corpus.root)
    corpus.assert_unchanged(snap)

    posixes = [p.as_posix() for p in files]
    assert "good.txt" in posixes
    assert "leak.txt" not in posixes
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("leak.txt" in r.getMessage() for r in warnings)


def test_discover_file_resolving_outside_is_skipped_with_warning(
    corpus: Corpus, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """File-level containment works without link rights: a file that resolves outside is skipped."""
    _write(corpus.root, "good.txt", "good")
    _write(corpus.root, "leak.txt", "stand-in for a link")
    real_resolve = Path.resolve
    outside = corpus.outside.resolve()

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "leak.txt":
            return outside
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fake_resolve)

    snap = corpus.snapshot()
    with caplog.at_level(logging.DEBUG, logger=DISCOVER_LOGGER):
        files = discover_files(corpus.root)
    monkeypatch.undo()
    corpus.assert_unchanged(snap)

    posixes = [p.as_posix() for p in files]
    assert "good.txt" in posixes
    assert "leak.txt" not in posixes
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("leak.txt" in r.getMessage() for r in warnings)


def test_discover_resolve_runtime_error_skips_entry(
    corpus: Corpus, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A RuntimeError from resolve() (symlink loop on POSIX) skips that entry with a WARNING."""
    _write(corpus.root, "good.txt", "good")
    _write(corpus.root, "loop.txt", "stand-in for a loop")
    real_resolve = Path.resolve

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "loop.txt":
            raise RuntimeError("Symlink loop from " + str(self))
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fake_resolve)

    snap = corpus.snapshot()
    with caplog.at_level(logging.WARNING, logger=DISCOVER_LOGGER):
        files = discover_files(corpus.root)
    monkeypatch.undo()
    corpus.assert_unchanged(snap)

    posixes = [p.as_posix() for p in files]
    assert "good.txt" in posixes
    assert "loop.txt" not in posixes
    messages = [r.getMessage() for r in caplog.records]
    assert any("loop.txt" in m for m in messages)
    assert all("Symlink loop" not in m for m in messages)


def test_discover_skips_link_pointing_inside(
    corpus: Corpus, caplog: pytest.LogCaptureFixture
) -> None:
    """A link pointing inside the corpus is skipped too, with a DEBUG line and no WARNING."""
    _write(corpus.root, "real_dir/note.txt", "hello")
    make_dir_link(corpus.root / "inside_link", corpus.root / "real_dir")

    snap = corpus.snapshot()
    with caplog.at_level(logging.DEBUG, logger=DISCOVER_LOGGER):
        files = discover_files(corpus.root)
    corpus.assert_unchanged(snap)

    posixes = [p.as_posix() for p in files]
    assert "real_dir/note.txt" in posixes
    assert all(not p.startswith("inside_link") for p in posixes)
    debug = [r for r in caplog.records if r.levelno == logging.DEBUG]
    assert any("inside_link" in r.getMessage() for r in debug)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_discover_survives_symlink_loop(corpus: Corpus) -> None:
    """A self-referencing symlink skips that entry and does not abort discovery."""
    _write(corpus.root, "good.txt", "good")
    make_file_link(corpus.root / "loop.txt", Path("loop.txt"))

    snap = corpus.snapshot()
    files = discover_files(corpus.root)
    corpus.assert_unchanged(snap)

    posixes = [p.as_posix() for p in files]
    assert "good.txt" in posixes
    assert "loop.txt" not in posixes
