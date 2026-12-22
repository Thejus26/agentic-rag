"""Optional live smoke test against the configured LLM and real embedder."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from dotenv import dotenv_values

from agentic_rag import cli
from agentic_rag.config import Settings, load_settings
from agentic_rag.embeddings import build_embedding_client
from agentic_rag.errors import ConfigError
from agentic_rag.ingest import ingest_corpus


class _Env(dict[str, str]):
    """Environment mapping whose repr never shows keys, since pytest prints frame arguments."""

    def __repr__(self) -> str:
        return "<env redacted>"


def _merged_env() -> dict[str, str]:
    values = dotenv_values(Path(__file__).resolve().parents[1] / ".env")
    env: dict[str, str] = {k: v for k, v in values.items() if v is not None}
    env.update(os.environ)
    return env


def _load_live_settings(corpus_dir: Path, index_dir: Path) -> Settings:
    env = _Env(_merged_env())
    env["CORPUS_DIR"] = str(corpus_dir)
    env["INDEX_DIR"] = str(index_dir)
    try:
        return load_settings(env)
    except ConfigError as exc:
        message = str(exc)
    # Outside the except block and without a traceback, so no frame can show a key.
    pytest.fail(message, pytrace=False)


def test_config_failure_does_not_expose_the_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "fake-key-that-must-not-show"
    monkeypatch.setitem(globals(), "_merged_env", lambda: {"LLM_API_KEY": secret})

    with pytest.raises(pytest.fail.Exception) as failure:
        _load_live_settings(tmp_path / "corpus", tmp_path / "index")

    assert failure.value.pytrace is False
    assert secret not in str(failure.value)
    assert failure.value.__context__ is None
    assert secret not in repr(_Env({"LLM_API_KEY": secret}))


@pytest.mark.live
def test_live_cli_smoke(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    if not _merged_env().get("LLM_API_KEY"):
        pytest.skip("LLM_API_KEY is unset; skipping live smoke test")

    corpus_dir = tmp_path / "corpus"
    index_dir = tmp_path / "index"
    corpus_dir.mkdir()
    (corpus_dir / "budget-note.txt").write_text(
        "Q2 cloud compute budget is $12,400 for staging and production servers.",
        encoding="utf-8",
    )
    (corpus_dir / "release-note.txt").write_text(
        "The next release checklist review is scheduled for Friday morning.",
        encoding="utf-8",
    )

    def settings_factory() -> Settings:
        return _load_live_settings(corpus_dir, index_dir)

    settings = settings_factory()
    embedder = build_embedding_client(settings)
    ingest_corpus(settings, embedder)

    exit_code = cli.main(
        ["What is the Q2 cloud compute budget?"],
        settings_factory=settings_factory,
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.out.strip() != ""
