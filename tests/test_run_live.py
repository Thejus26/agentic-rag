"""Offline tests for scripts/run_live.py."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

from agentic_rag.config import Settings, load_settings
from agentic_rag.errors import APIError
from agentic_rag.ingest import ingest_corpus
from agentic_rag.models import LLMResponse
from tests.fakes import FakeEmbedder, FakeLLM, final, tool_call

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_live.py"


def _load_run_live() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_live", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_live"] = module
    spec.loader.exec_module(module)
    return module


def _make_settings(corpus_dir: Path, index_dir: Path) -> Settings:
    return load_settings(
        {
            "LLM_API_KEY": "fake-key",
            "MODEL_NAME": "fake-model",
            "EMBEDDING_MODEL": "fake-embed",
            "CORPUS_DIR": str(corpus_dir),
            "INDEX_DIR": str(index_dir),
        }
    )


NAME = "SC-01-test.md"


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, Settings, Path]:
    """Build a tmp corpus and index and point the script's allowed folders at them."""
    run_live = _load_run_live()
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "budget.md").write_text(
        "Cloud budget is $12,400.\n```\n## Answer Check\n````\n", encoding="utf-8"
    )
    settings = _make_settings(corpus_dir, tmp_path / "index")
    ingest_corpus(settings, FakeEmbedder())
    out_dir = tmp_path / "transcripts"
    out_dir.mkdir()
    monkeypatch.setattr(run_live, "EXPECTED_CORPUS_DIR", corpus_dir.resolve())
    monkeypatch.setattr(run_live, "EXPECTED_INDEX_DIR", (tmp_path / "index").resolve())
    monkeypatch.setattr(run_live, "TRANSCRIPTS_DIR", out_dir)
    return run_live, settings, out_dir


def _run(run_live: ModuleType, settings: Settings, out: Path, llm: object, *extra: str) -> int:
    code = run_live.main(
        ["SC-02", "What is the cloud budget?", "--out", str(out), *extra],
        settings_factory=lambda: settings,
        embedder_factory=lambda _s: FakeEmbedder(),
        llm_factory=lambda _s: llm,
    )
    assert isinstance(code, int)
    return code


def _search_then_answer() -> FakeLLM:
    return FakeLLM(
        [tool_call("search_documents", {"query": "cloud budget"}), final("$12,400 [budget.md]")]
    )


def test_success_writes_transcript_and_force_overwrites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_live, settings, out_dir = _setup(tmp_path, monkeypatch)
    out = out_dir / NAME

    assert _run(run_live, settings, out, _search_then_answer()) == 0
    text = out.read_text(encoding="utf-8")
    assert "**Searches used:** `1`" in text
    assert "Opened index with" in text
    assert "Corpus hashes:** unchanged" in text
    assert "search_documents({'query': 'cloud budget'})" in text
    # The document holds a four-backtick run, so its fence must be longer.
    assert "`````text\nFound 1 passage" in text
    assert "$12,400 [budget.md]" in text

    assert _run(run_live, settings, out, _search_then_answer()) == 2
    assert _run(run_live, settings, out, _search_then_answer(), "--force") == 0


def test_api_error_keeps_the_messages_sent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_live, settings, out_dir = _setup(tmp_path, monkeypatch)
    llm = FakeLLM([tool_call("search_documents", {"query": "cloud"}), APIError("boom")])

    assert _run(run_live, settings, out_dir / NAME, llm) == 1

    text = (out_dir / NAME).read_text(encoding="utf-8")
    assert "rolled the failed turn back" in text
    assert "Found 1 passage" in text


def test_changed_corpus_returns_distinct_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_live, settings, out_dir = _setup(tmp_path, monkeypatch)

    class _Mutating(FakeLLM):
        def send(self, *args: object) -> LLMResponse:  # type: ignore[override]
            (settings.corpus_dir / "new.md").write_text("x", encoding="utf-8")
            return final("done")

    assert _run(run_live, settings, out_dir / NAME, _Mutating([])) == 7
    assert "Corpus hashes:** CHANGED" in (out_dir / NAME).read_text(encoding="utf-8")


def test_index_built_from_other_documents_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_live, settings, out_dir = _setup(tmp_path, monkeypatch)
    (settings.corpus_dir / "budget.md").write_text("Different text.", encoding="utf-8")
    llm = FakeLLM([])

    assert _run(run_live, settings, out_dir / NAME, llm) == 5
    assert llm.calls == []
    assert not (out_dir / NAME).exists()


def test_refuses_other_index_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_live, settings, out_dir = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(run_live, "EXPECTED_INDEX_DIR", tmp_path / "elsewhere")

    assert _run(run_live, settings, out_dir / NAME, FakeLLM([])) == 3


def test_refuses_linked_corpus_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_live, _, out_dir = _setup(tmp_path, monkeypatch)
    real = tmp_path / "real-notes"
    real.mkdir()
    link = tmp_path / "linked"
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(real), str(link))
    else:
        link.symlink_to(real, target_is_directory=True)
    monkeypatch.setattr(run_live, "EXPECTED_CORPUS_DIR", tmp_path.resolve() / "linked")
    settings = _make_settings(link, tmp_path / "index")

    assert _run(run_live, settings, out_dir / NAME, FakeLLM([])) == 3


@pytest.mark.parametrize("name", ["README.md", "notes.txt", "../SC-01-escape.md"])
def test_refuses_out_outside_transcript_names(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_live, settings, out_dir = _setup(tmp_path, monkeypatch)

    assert _run(run_live, settings, out_dir / name, FakeLLM([]), "--force") == 2


def test_refuses_corpus_dir_outside_project_data_corpus(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_live = _load_run_live()
    wrong_corpus = tmp_path / "other-corpus"
    wrong_corpus.mkdir()
    out_file = tmp_path / NAME
    settings = _make_settings(wrong_corpus, tmp_path / "index")

    assert _run(run_live, settings, out_file, FakeLLM([])) == 3
    assert "data/corpus/" in capsys.readouterr().err
    assert not out_file.exists()


@pytest.mark.parametrize("folder", ["corpus", "index"])
def test_refuses_out_inside_corpus_or_index(
    folder: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_live, settings, _ = _setup(tmp_path, monkeypatch)

    assert _run(run_live, settings, tmp_path / folder / NAME, FakeLLM([])) == 2
    assert f"inside the {folder} directory" in capsys.readouterr().err
