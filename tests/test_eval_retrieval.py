"""Offline tests for scripts/eval_retrieval.py."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from agentic_rag.errors import ConfigError, EmbeddingError
from agentic_rag.ingest import ingest_corpus
from agentic_rag.retrieval.search import search
from scripts.eval_retrieval import Question, evaluate_retrieval, main
from tests.conftest import Corpus
from tests.fakes import FakeEmbedder
from tests.helpers import build_index, make_settings


@pytest.fixture(autouse=True)
def _restore_logging_state() -> Iterator[None]:
    """Prevent main()'s logging.basicConfig(force=True) from leaking into later test modules."""
    root = logging.getLogger()
    project = logging.getLogger("agentic_rag")
    old_handlers = list(root.handlers)
    old_root_level = root.level
    old_project_level = project.level
    try:
        yield
    finally:
        root.handlers[:] = old_handlers
        root.setLevel(old_root_level)
        project.setLevel(old_project_level)


def _write_question_set(
    path: Path,
    questions: list[dict[str, Any]],
    *,
    status: str = "reviewed",
) -> Path:
    payload = {
        "status": status,
        "reviewed_on": "2026-12-22" if status == "reviewed" else None,
        "fairness_rules": [],
        "questions": questions,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _persist_index(corpus: Corpus, index_dir: Path, embedder: FakeEmbedder) -> None:
    settings = make_settings(corpus.root, index_dir)
    ingest_corpus(settings, embedder)


def test_evaluate_retrieval_hit_miss_rank_skip_and_unanswerable(corpus: Corpus) -> None:
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder, 1000, 200)
    questions = [
        Question("Q-01", "What can you help me with?", "no-search", None),
        Question("Q-02", "cloud compute budget", "single-search", "budget-q2.txt"),
        Question("Q-03", "cloud compute budget", "needs-rewrite", "nonexistent.txt"),
        Question("Q-04", "dental vision insurance", "unanswerable", None),
    ]

    results = evaluate_retrieval(questions, embedder, store, top_k=3)
    by_id = {r.question_id: r for r in results}

    assert by_id["Q-01"].hit is None
    assert by_id["Q-01"].rank is None
    assert by_id["Q-01"].top_score is None
    assert by_id["Q-01"].kept == 0

    assert by_id["Q-02"].hit is True
    assert by_id["Q-02"].rank == 1
    assert by_id["Q-02"].top_score is not None

    assert by_id["Q-03"].hit is False
    assert by_id["Q-03"].rank is None

    assert by_id["Q-04"].hit is None
    assert by_id["Q-04"].rank is None
    assert by_id["Q-04"].kept <= 3


def test_evaluate_retrieval_unanswerable_with_threshold(corpus: Corpus) -> None:
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder, 1000, 200)
    questions = [Question("Q-01", "dental vision insurance", "unanswerable", None)]

    no_thresh = evaluate_retrieval(questions, embedder, store, top_k=5)
    high_thresh = evaluate_retrieval(questions, embedder, store, top_k=5, min_score=1.1)

    assert no_thresh[0].kept >= 1
    assert high_thresh[0].kept == 0
    assert high_thresh[0].top_score is None


def test_main_prints_results_summary_and_no_paths_or_passage_text(
    corpus: Corpus, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    index_dir = tmp_path / "index"
    embedder = FakeEmbedder()
    _persist_index(corpus, index_dir, embedder)
    settings = make_settings(corpus.root, index_dir)
    qfile = _write_question_set(
        tmp_path / "questions.json",
        [
            {
                "id": "Q-01",
                "question": "What can you do?",
                "kind": "no-search",
                "expected_source": None,
            },
            {
                "id": "Q-02",
                "question": "Q2 cloud compute budget",
                "kind": "single-search",
                "expected_source": "budget-q2.txt",
            },
            {
                "id": "Q-03",
                "question": "yearly retreat dates",
                "kind": "needs-rewrite",
                "expected_source": "offsite-plan.txt",
            },
            {
                "id": "Q-04",
                "question": "dental vision insurance",
                "kind": "unanswerable",
                "expected_source": None,
            },
        ],
    )

    # Snapshot covers all of tmp_path, so both the corpus and the persisted index.
    before = corpus.snapshot()
    assert any(name.startswith("index/") for name in before)
    code = main(
        ["--questions", str(qfile), "--top-k", "1"],
        settings_factory=lambda: settings,
        embedder_factory=lambda _s: embedder,
    )
    corpus.assert_unchanged(before)

    assert code == 0
    out = capsys.readouterr().out
    assert "Q-01 no-search expected=none skipped" in out
    assert "Q-02 single-search expected=budget-q2.txt HIT rank=1" in out
    assert "Q-04 unanswerable expected=none n/a rank=-" in out
    assert "Summary:" in out
    assert "overall hit rate:" in out
    assert "mean rank of hits:" in out
    assert "lowest top score (answerable hits):" in out
    assert "highest top score (unanswerable):" in out
    # No absolute paths or passage text
    assert str(corpus.root) not in out
    assert str(index_dir) not in out
    assert "$12,400" not in out


def test_main_draft_warning_on_stderr(
    corpus: Corpus, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    index_dir = tmp_path / "index"
    embedder = FakeEmbedder()
    _persist_index(corpus, index_dir, embedder)
    settings = make_settings(corpus.root, index_dir)
    qfile = _write_question_set(
        tmp_path / "questions.json",
        [{"id": "Q-01", "question": "Hello?", "kind": "no-search", "expected_source": None}],
        status="draft",
    )

    code = main(
        ["--questions", str(qfile)],
        settings_factory=lambda: settings,
        embedder_factory=lambda _s: embedder,
    )
    assert code == 0
    assert "draft" in capsys.readouterr().err.lower()


def _q(qid: str, question: str, kind: str, source: str | None) -> dict[str, Any]:
    return {"id": qid, "question": question, "kind": kind, "expected_source": source}


def _run(
    corpus: Corpus, tmp_path: Path, questions: list[dict[str, Any]], *args: str, **overrides: str
) -> int:
    """Persist an index with default settings, then run main() with ``overrides`` applied."""
    index_dir = tmp_path / "index"
    embedder = FakeEmbedder()
    if not index_dir.exists():
        _persist_index(corpus, index_dir, embedder)
    settings = make_settings(corpus.root, index_dir, **overrides)
    qfile = _write_question_set(tmp_path / "questions.json", questions)
    return main(
        ["--questions", str(qfile), *args],
        settings_factory=lambda: settings,
        embedder_factory=lambda _s: embedder,
    )


def test_main_summary_numbers_and_miss_line(
    corpus: Corpus, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    questions = [
        _q("Q-01", "Q2 cloud compute budget", "single-search", "budget-q2.txt"),
        _q("Q-02", "Q2 cloud compute budget", "needs-rewrite", "nonexistent.txt"),
        _q("Q-03", "dental vision insurance", "unanswerable", None),
    ]
    assert _run(corpus, tmp_path, questions, "--top-k", "1") == 0
    captured = capsys.readouterr()
    store = build_index(corpus.root, FakeEmbedder(), 1000, 200)
    scores = {
        text: search(text, FakeEmbedder(), store, top_k=1)[0].score
        for text in ("Q2 cloud compute budget", "dental vision insurance")
    }

    assert "Q-02 needs-rewrite expected=nonexistent.txt MISS rank=- top=" in captured.out
    assert "  single-search: 1/1\n" in captured.out
    assert "  needs-rewrite: 0/1\n" in captured.out
    assert "overall hit rate: 1/2 (50.0%)" in captured.out
    assert "mean rank of hits: 1.00" in captured.out
    assert f"(answerable hits): {scores['Q2 cloud compute budget']:.3f}" in captured.out
    assert f"(unanswerable): {scores['dental vision insurance']:.3f}" in captured.out
    assert "draft" not in captured.err


def test_main_top_k_and_min_score_take_effect(
    corpus: Corpus, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    questions = [_q("Q-01", "cloud compute budget", "unanswerable", None)]
    for args, kept in ((("--top-k", "1"), 1), (("--top-k", "2"), 2), (("--min-score", "1.1"), 0)):
        assert _run(corpus, tmp_path, questions, *args) == 0
        assert f"kept={kept}\n" in capsys.readouterr().out


def test_evaluate_retrieval_reports_rank_below_first(corpus: Corpus) -> None:
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder, 1000, 200)
    query = "cloud compute budget"
    sources = [hit.chunk.source for hit in search(query, embedder, store, top_k=5)]
    second = sources[1]
    assert second != sources[0]

    result = evaluate_retrieval(
        [Question("Q-01", query, "single-search", second)], embedder, store, top_k=5
    )[0]

    assert result.rank == 2


def _file_with(**changes: Any) -> bytes:
    question = _q("Q-01", "Hello?", "single-search", "a.txt") | changes
    return json.dumps({"status": "reviewed", "questions": [question]}).encode()


@pytest.mark.parametrize(
    "content",
    [
        b"{not json",
        '{"status": "reviewed"}'.encode("utf-16"),
        b"[" * 100_000,
        b'{"status": {}, "questions": []}',
        b'{"status": "reviewed", "questions": []}',
        _file_with(kind=[]),
        _file_with(kind="other"),
        _file_with(id="Q-01\nQ-99 HIT"),
        _file_with(expected_source=None),
        _file_with(expected_source="C:\\Users\\someone\\a.txt"),
        _file_with(expected_source="/etc/a.txt"),
        _file_with(expected_source="../a.txt"),
        _file_with(expected_source="a.txt\nforged"),
    ],
)
def test_main_invalid_question_file_returns_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: bytes
) -> None:
    bad = tmp_path / "bad.json"
    bad.write_bytes(content)

    assert main(["--questions", str(bad)]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: ")
    assert len(captured.err.splitlines()) == 1
    assert str(tmp_path) not in captured.err


def test_main_missing_file_duplicate_id_and_bad_options_return_2(
    corpus: Corpus, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--questions", str(tmp_path / "missing.json")]) == 2
    twice = [_q("Q-01", "Hello?", "no-search", None)] * 2
    assert _run(corpus, tmp_path, twice) == 2
    assert main(["--top-k", "0"]) == 2
    assert main(["--min-score", "nan"]) == 2
    assert str(tmp_path) not in capsys.readouterr().err


@pytest.mark.parametrize(
    "overrides", [{"CHUNK_SIZE": "900"}, {"CHUNK_OVERLAP": "100"}], ids=["size", "overlap"]
)
def test_main_mismatched_chunk_settings_return_1(
    corpus: Corpus,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    overrides: dict[str, str],
) -> None:
    questions = [_q("Q-01", "cloud compute budget", "single-search", "budget-q2.txt")]

    assert _run(corpus, tmp_path, questions, **overrides) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: ")


def test_main_mismatched_embedding_model_returns_1(
    corpus: Corpus, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    index_dir = tmp_path / "index"
    _persist_index(corpus, index_dir, FakeEmbedder())
    settings = make_settings(corpus.root, index_dir)
    qfile = _write_question_set(
        tmp_path / "questions.json", [_q("Q-01", "Hello?", "no-search", None)]
    )
    other = FakeEmbedder()
    other.model_name = "other-model"

    code = main(
        ["--questions", str(qfile)],
        settings_factory=lambda: settings,
        embedder_factory=lambda _s: other,
    )

    assert code == 1
    assert "error:" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("error", "code", "message"),
    [
        (ConfigError("CHUNK_OVERLAP is wrong."), 3, "CHUNK_OVERLAP"),
        (EmbeddingError("boom"), 1, "boom"),
        (KeyboardInterrupt(), 130, "interrupted"),
        (OSError("C:/secret/path"), 1, "unexpected (OSError)"),
    ],
)
def test_main_errors_are_one_line(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    error: BaseException,
    code: int,
    message: str,
) -> None:
    qfile = _write_question_set(
        tmp_path / "questions.json", [_q("Q-01", "Hello?", "no-search", None)]
    )

    def failing_settings() -> Any:
        raise error

    assert main(["--questions", str(qfile)], settings_factory=failing_settings) == code

    err = capsys.readouterr().err
    assert message in err
    assert len(err.splitlines()) == 1
    assert "secret" not in err
