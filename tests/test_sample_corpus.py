"""Tests for the sample-corpus writer used on fresh clones."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.sample_corpus import main, write_sample_corpus


def test_writes_documents_into_new_folder(tmp_path: Path) -> None:
    root = tmp_path / "data" / "corpus"
    assert main([str(root)]) == 0
    assert "$12,400" in (root / "budget-q2.txt").read_text(encoding="utf-8")
    assert (root / "archive" / "old-notes.txt").is_file()


def test_refuses_to_overwrite_existing_documents(tmp_path: Path) -> None:
    mine = tmp_path / "budget-q2.txt"
    mine.write_text("my real notes", encoding="utf-8")

    with pytest.raises(FileExistsError):
        write_sample_corpus(tmp_path)

    assert main([str(tmp_path)]) == 1
    assert mine.read_text(encoding="utf-8") == "my real notes"
    assert [p.name for p in tmp_path.iterdir()] == ["budget-q2.txt"]


def test_wrong_argument_count_is_a_usage_error() -> None:
    assert main([]) == 2
