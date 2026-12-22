"""Offline tests for the agentic_rag CLI."""

from __future__ import annotations

import ast
import io
import logging
import re
import sqlite3
import subprocess
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from agentic_rag.cli import (
    EXIT_CONFIG,
    EXIT_EMBEDDING,
    EXIT_INDEX,
    EXIT_INTERRUPTED,
    EXIT_LLM_ERROR,
    EXIT_MAX_STEPS,
    EXIT_OK,
    EXIT_USAGE,
    main,
)
from agentic_rag.config import Settings, load_settings
from agentic_rag.errors import (
    APIError,
    ConfigError,
    EmbeddingError,
    LLMTimeoutError,
    RateLimitError,
)
from agentic_rag.models import Chunk, Message, ToolSchema
from agentic_rag.store import (
    MSG_CHUNK_SETTINGS,
    MSG_DIMENSION,
    MSG_EMPTY,
    MSG_FORMAT,
    MSG_MODEL,
    MSG_NOT_FOUND,
    SCHEMA_VERSION,
    IndexMetadata,
    create_store,
)
from tests.fakes import FakeEmbedder, FakeLLM, final, tool_call
from tests.helpers import make_settings

_INGEST_HINT = r"Build or rebuild the index with: .\.venv\Scripts\python.exe scripts\ingest.py"
_SECRET_KEY = "test-key"  # the LLM_API_KEY that tests.helpers.make_settings sets
_NOISY_LIBRARIES = ("httpx", "httpcore", "urllib3", "huggingface_hub", "fsspec", "filelock")

# Index metadata must match what make_settings produces (the default chunk settings).
_CHUNK_SIZE = 1000
_CHUNK_OVERLAP = 200


@pytest.fixture(autouse=True)
def _restore_logging() -> Iterator[None]:
    """main() reconfigures the root logger (force=True) and pins library levels: undo both."""
    root = logging.getLogger()
    old_level = root.level
    old_handlers = list(root.handlers)
    old_levels = {name: logging.getLogger(name).level for name in _NOISY_LIBRARIES}
    try:
        yield
    finally:
        root.setLevel(old_level)
        root.handlers[:] = old_handlers
        for name, level in old_levels.items():
            logging.getLogger(name).setLevel(level)


class _InterruptingLLM:
    """An LLM whose call is interrupted (FakeLLM cannot raise a non-Exception)."""

    def send(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSchema],
        system: str,
    ) -> object:
        raise KeyboardInterrupt


class _BadDimensionEmbedder:
    """Passes the factory step but fails when the vector size is read (spec requirement 12)."""

    model_name = "fake-embedder"

    @property
    def dimension(self) -> int:
        raise EmbeddingError("could not read the embedding size")

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raise AssertionError("embed must not be called")


def _settings(tmp_path: Path, **overrides: str) -> Settings:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    return make_settings(corpus_dir, tmp_path / "index", **overrides)


def _build_disk_index(
    index_dir: Path,
    embedder: FakeEmbedder | None = None,
    *,
    model_name: str = "fake-embedder",
    chunk_size: int = _CHUNK_SIZE,
    chunk_overlap: int = _CHUNK_OVERLAP,
    chunks: list[Chunk] | None = None,
    schema_version: int = SCHEMA_VERSION,
) -> Path:
    emb = embedder or FakeEmbedder()
    meta = IndexMetadata(
        embedding_model=model_name,
        dimension=emb.dimension,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        schema_version=schema_version,
    )
    store = create_store(index_dir, meta)
    items = (
        chunks
        if chunks is not None
        else [
            Chunk(
                id="notes.md#0",
                source="notes.md",
                page=None,
                index=0,
                text="The Q3 budget is approved for 42 dollars.",
            ),
            Chunk(
                id="notes.md#1",
                source="notes.md",
                page=None,
                index=1,
                text="Project alpha ships in December.",
            ),
        ]
    )
    if items:
        store.add(items, emb.embed([c.text for c in items]))
    store.save()
    return index_dir


def _run_with_fakes(
    tmp_path: Path,
    argv: list[str],
    llm: object,
    *,
    embedder: FakeEmbedder | None = None,
    input_fn: object | None = None,
    **overrides: str,
) -> int:
    """Run main() against a real on-disk index, built once per ``tmp_path`` if absent."""
    emb = embedder or FakeEmbedder()
    settings = _settings(tmp_path, **overrides)
    if not (settings.index_dir / "index.db").exists():
        _build_disk_index(settings.index_dir, emb)
    kwargs: dict[str, object] = {
        "settings_factory": lambda: settings,
        "embedder_factory": lambda _s: emb,
        "llm_factory": lambda _s: llm,
    }
    if input_fn is not None:
        kwargs["input_fn"] = input_fn
    return main(argv, **kwargs)  # type: ignore[arg-type]


_LOG_LINE = re.compile(r"^(DEBUG|INFO|WARNING|ERROR|CRITICAL) \S+: ")


def _cli_err(err: str) -> str:
    """Return stderr without log lines (the default WARNING level shows library warnings)."""
    kept = [line for line in err.splitlines(keepends=True) if not _LOG_LINE.match(line)]
    return "".join(kept)


def _assert_clean_output(out: str, err: str, tmp_path: Path) -> None:
    assert "Traceback" not in err
    assert _SECRET_KEY not in out
    assert _SECRET_KEY not in err
    assert str(tmp_path) not in out
    assert str(tmp_path) not in err


def test_single_question_after_search(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    llm = FakeLLM(
        [
            tool_call("search_documents", {"query": "Q3 budget"}),
            final("The Q3 budget is 42 dollars [notes.md]."),
        ]
    )
    code = _run_with_fakes(tmp_path, ["What is the Q3 budget?"], llm)
    captured = capsys.readouterr()
    assert code == EXIT_OK
    assert captured.out == "The Q3 budget is 42 dollars [notes.md].\n"
    assert captured.err == ""
    _assert_clean_output(captured.out, captured.err, tmp_path)

    # The search really ran against the on-disk index: the second model call carries a tool
    # observation holding a passage, not an error or an empty result.
    assert len(llm.calls) == 2
    observation = llm.calls[1][0][-1]
    assert observation.role == "tool"
    assert not observation.content.startswith("Error:")
    assert "notes.md" in observation.content
    assert "42 dollars" in observation.content


@pytest.mark.parametrize(
    ("flags", "expected_level"),
    [
        ([], logging.WARNING),
        (["-v"], logging.INFO),
        (["-vv"], logging.DEBUG),
    ],
)
def test_verbosity_sets_root_level(
    tmp_path: Path,
    flags: list[str],
    expected_level: int,
) -> None:
    llm = FakeLLM([final("ok")])
    code = _run_with_fakes(tmp_path, [*flags, "hello"], llm)
    assert code == EXIT_OK
    assert logging.getLogger().level == expected_level


def test_verbose_writes_formatted_info_lines_to_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    llm = FakeLLM([final("ok")])
    code = _run_with_fakes(tmp_path, ["-v", "hello"], llm)
    captured = capsys.readouterr()
    assert code == EXIT_OK
    assert captured.out == "ok\n"
    assert re.search(r"^INFO agentic_rag\.agent: step=1 ", captured.err, re.MULTILINE)


def test_default_verbosity_hides_info_lines(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    llm = FakeLLM([final("ok")])
    _run_with_fakes(tmp_path, ["hello"], llm)
    assert capsys.readouterr().err == ""


def test_noisy_libraries_are_pinned_and_silent_at_vv(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    llm = FakeLLM([final("ok")])
    code = _run_with_fakes(tmp_path, ["-vv", "hello"], llm)
    assert code == EXIT_OK
    for name in _NOISY_LIBRARIES:
        assert logging.getLogger(name).level == logging.WARNING, name
    capsys.readouterr()

    # Records these libraries emit at DEBUG (URLs, absolute cache and lock paths) are dropped,
    # while the root handler is still active.
    logging.getLogger("urllib3.connectionpool").debug("https://host.invalid/secret-path")
    logging.getLogger("filelock").debug("Attempting to acquire lock on C:\\abs\\cache")
    logging.getLogger("huggingface_hub.file_download").info("downloading https://hf.invalid/x")
    assert capsys.readouterr().err == ""


def test_interactive_keeps_history_and_ignores_blank_lines(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    inputs = iter(["", "   ", "first question", "second question", "exit"])
    llm = FakeLLM([final("first answer"), final("second answer")])
    code = _run_with_fakes(tmp_path, [], llm, input_fn=lambda _prompt: next(inputs))
    captured = capsys.readouterr()
    assert code == EXIT_OK
    assert "2 passages" in captured.out
    assert "exit" in captured.out.splitlines()[0]  # the banner says how to quit
    assert "first answer\n" in captured.out
    assert "second answer\n" in captured.out
    assert len(llm.calls) == 2
    second_messages = [m.content for m in llm.calls[1][0]]
    assert "first question" in second_messages
    assert "first answer" in second_messages
    _assert_clean_output(captured.out, captured.err, tmp_path)


def test_interactive_gives_each_question_a_fresh_search_budget(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    inputs = iter(["first", "second", "exit"])
    llm = FakeLLM(
        [
            tool_call("search_documents", {"query": "Q3 budget"}),
            final("first answer"),
            tool_call("search_documents", {"query": "alpha"}),
            final("second answer"),
        ]
    )
    code = _run_with_fakes(tmp_path, [], llm, input_fn=lambda _p: next(inputs), MAX_SEARCHES="1")
    captured = capsys.readouterr()
    assert code == EXIT_OK
    assert "second answer\n" in captured.out
    # With a budget of 1, the second question's search only works if the budget was reset.
    second_observation = llm.calls[3][0][-1]
    assert second_observation.role == "tool"
    assert "Search limit reached" not in second_observation.content
    assert "alpha" in second_observation.content


def test_interactive_quit_and_eof(tmp_path: Path) -> None:
    llm_quit = FakeLLM([])
    code_quit = _run_with_fakes(tmp_path, [], llm_quit, input_fn=lambda _p: "quit")
    assert code_quit == EXIT_OK
    assert len(llm_quit.calls) == 0

    def _eof(_prompt: str) -> str:
        raise EOFError

    llm_eof = FakeLLM([])
    code_eof = _run_with_fakes(tmp_path / "eof", [], llm_eof, input_fn=_eof)
    assert code_eof == EXIT_OK
    assert len(llm_eof.calls) == 0


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_single_question_returns_usage_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    blank: str,
) -> None:
    llm = FakeLLM([])
    code = _run_with_fakes(tmp_path, [blank], llm)
    captured = capsys.readouterr()
    assert code == EXIT_USAGE
    assert captured.err == "Error: the question must not be empty\n"
    assert captured.out == ""
    assert len(llm.calls) == 0


@pytest.mark.parametrize(
    ("exc", "expected_err"),
    [
        (LLMTimeoutError("timed out"), "Error: the model API timed out\n"),
        (RateLimitError("429"), "Error: the model API rate limit was reached\n"),
        (APIError("provider error"), "Error: provider error\n"),
    ],
)
def test_llm_errors_in_single_mode(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    exc: Exception,
    expected_err: str,
) -> None:
    llm = FakeLLM([exc])
    code = _run_with_fakes(tmp_path, ["question"], llm)
    captured = capsys.readouterr()
    assert code == EXIT_LLM_ERROR
    assert _cli_err(captured.err) == expected_err
    assert captured.out == ""
    _assert_clean_output(captured.out, captured.err, tmp_path)


def test_missing_api_key_returns_config_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    llm = FakeLLM([])
    code = main(
        ["question"],
        settings_factory=lambda: load_settings(
            {
                "MODEL_NAME": "fake-model",
                "EMBEDDING_MODEL": "fake-embedder",
                "CORPUS_DIR": str(tmp_path / "corpus"),
                "INDEX_DIR": str(tmp_path / "index"),
            }
        ),
        embedder_factory=lambda _s: FakeEmbedder(),
        llm_factory=lambda _s: llm,
    )
    captured = capsys.readouterr()
    assert code == EXIT_CONFIG
    assert "LLM_API_KEY" in captured.err
    assert captured.out == ""
    assert len(llm.calls) == 0
    _assert_clean_output(captured.out, captured.err, tmp_path)


def test_config_error_from_embedder_factory_returns_3(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def _boom(_s: Settings) -> FakeEmbedder:
        raise ConfigError("project configuration could not be found")

    llm = FakeLLM([])
    settings = _settings(tmp_path)
    code = main(
        ["question"],
        settings_factory=lambda: settings,
        embedder_factory=_boom,
        llm_factory=lambda _s: llm,
    )
    captured = capsys.readouterr()
    assert code == EXIT_CONFIG
    assert captured.err == "Error: project configuration could not be found\n"
    assert captured.out == ""
    assert len(llm.calls) == 0


def test_config_error_from_llm_factory_returns_3(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def _boom(_s: Settings) -> FakeLLM:
        raise ConfigError("LLM_BASE_URL is invalid")

    emb = FakeEmbedder()
    settings = _settings(tmp_path)
    _build_disk_index(settings.index_dir, emb)
    code = main(
        ["question"],
        settings_factory=lambda: settings,
        embedder_factory=lambda _s: emb,
        llm_factory=_boom,
    )
    captured = capsys.readouterr()
    assert code == EXIT_CONFIG
    assert captured.err == "Error: LLM_BASE_URL is invalid\n"
    assert captured.out == ""


def test_max_iterations_single_mode(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    llm = FakeLLM(
        [
            tool_call("search_documents", {"query": "a"}),
            tool_call("search_documents", {"query": "b"}),
        ]
    )
    code = _run_with_fakes(tmp_path, ["question"], llm, MAX_ITERATIONS="2")
    captured = capsys.readouterr()
    assert code == EXIT_MAX_STEPS
    assert _cli_err(captured.err) == "Error: the agent used all 2 steps without finishing\n"
    assert captured.out == ""
    _assert_clean_output(captured.out, captured.err, tmp_path)


def test_max_iterations_in_interactive_mode_resets_and_continues(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    inputs = iter(["looping", "next", "exit"])
    llm = FakeLLM(
        [
            tool_call("search_documents", {"query": "a"}),
            tool_call("search_documents", {"query": "b"}),
            final("recovered"),
        ]
    )
    code = _run_with_fakes(tmp_path, [], llm, input_fn=lambda _p: next(inputs), MAX_ITERATIONS="2")
    captured = capsys.readouterr()
    assert code == EXIT_OK
    assert _cli_err(captured.err) == "Error: the agent used all 2 steps without finishing\n"
    assert "recovered\n" in captured.out
    # reset() cleared the history before the second question
    third_call_messages = [m.content for m in llm.calls[2][0]]
    assert "looping" not in third_call_messages
    _assert_clean_output(captured.out, captured.err, tmp_path)


def test_llm_error_in_interactive_mode_continues(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    inputs = iter(["fail", "ok", "exit"])
    llm = FakeLLM([APIError("temporary failure"), final("still working")])
    code = _run_with_fakes(tmp_path, [], llm, input_fn=lambda _p: next(inputs))
    captured = capsys.readouterr()
    assert code == EXIT_OK
    assert _cli_err(captured.err) == "Error: temporary failure\n"
    assert "still working\n" in captured.out
    # The agent rolled back the failed turn: the next call sees only the new question.
    assert [(m.role, m.content) for m in llm.calls[1][0]] == [("user", "ok")]
    _assert_clean_output(captured.out, captured.err, tmp_path)


def test_embedding_error_from_factory_at_startup(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _boom(_s: Settings) -> FakeEmbedder:
        raise EmbeddingError("embedder unavailable")

    llm = FakeLLM([])
    settings = _settings(tmp_path)
    code = main(
        ["question"],
        settings_factory=lambda: settings,
        embedder_factory=_boom,
        llm_factory=lambda _s: llm,
    )
    captured = capsys.readouterr()
    assert code == EXIT_EMBEDDING
    assert captured.err == "Error: embedder unavailable\n"
    assert captured.out == ""
    assert len(llm.calls) == 0


def test_embedding_error_when_reading_vector_size(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    llm = FakeLLM([])
    settings = _settings(tmp_path)
    code = main(
        ["question"],
        settings_factory=lambda: settings,
        embedder_factory=lambda _s: _BadDimensionEmbedder(),  # type: ignore[arg-type,return-value]
        llm_factory=lambda _s: llm,
    )
    captured = capsys.readouterr()
    assert code == EXIT_EMBEDDING
    assert captured.err == "Error: could not read the embedding size\n"
    assert len(llm.calls) == 0


def test_keyboard_interrupt_at_prompt_returns_130(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _interrupt(_p: str) -> str:
        raise KeyboardInterrupt

    llm = FakeLLM([])
    code = _run_with_fakes(tmp_path, [], llm, input_fn=_interrupt)
    captured = capsys.readouterr()
    assert code == EXIT_INTERRUPTED
    assert captured.err == "Interrupted.\n"
    _assert_clean_output(captured.out, captured.err, tmp_path)


def test_keyboard_interrupt_during_agent_run_returns_130(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = _run_with_fakes(tmp_path, ["question"], _InterruptingLLM())
    captured = capsys.readouterr()
    assert code == EXIT_INTERRUPTED
    assert captured.err == "Interrupted.\n"
    assert captured.out == ""


def test_keyboard_interrupt_during_startup_returns_130(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _interrupt(_s: Settings) -> FakeEmbedder:
        raise KeyboardInterrupt

    llm = FakeLLM([])
    settings = _settings(tmp_path)
    code = main(
        ["question"],
        settings_factory=lambda: settings,
        embedder_factory=_interrupt,
        llm_factory=lambda _s: llm,
    )
    captured = capsys.readouterr()
    assert code == EXIT_INTERRUPTED
    assert captured.err == "Interrupted.\n"
    assert captured.out == ""
    assert len(llm.calls) == 0


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("missing", MSG_NOT_FOUND),
        ("empty", MSG_EMPTY),
        ("other_model", MSG_MODEL),
        ("other_dimension", MSG_DIMENSION),
        ("other_chunk_size", MSG_CHUNK_SETTINGS),
        ("unknown_schema", MSG_FORMAT),
    ],
)
def test_index_errors_return_exit_5_with_hint(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    case: str,
    message: str,
) -> None:
    index_dir = tmp_path / "index"
    emb = FakeEmbedder()
    if case == "empty":
        _build_disk_index(index_dir, emb, chunks=[])
    elif case == "other_model":
        _build_disk_index(index_dir, emb, model_name="different-model")
    elif case == "other_dimension":
        _build_disk_index(index_dir, FakeEmbedder(dimension=32))
    elif case == "other_chunk_size":
        _build_disk_index(index_dir, emb, chunk_size=500)
    elif case == "unknown_schema":
        _build_disk_index(index_dir, emb)
        with sqlite3.connect(index_dir / "index.db") as conn:
            conn.execute("UPDATE index_meta SET value = '999' WHERE key = 'schema_version'")
            conn.commit()

    llm = FakeLLM([])
    settings = _settings(tmp_path)
    code = main(
        ["question"],
        settings_factory=lambda: settings,
        embedder_factory=lambda _s: emb,
        llm_factory=lambda _s: llm,
    )
    captured = capsys.readouterr()
    assert code == EXIT_INDEX
    assert _cli_err(captured.err).splitlines() == [f"Error: {message}", _INGEST_HINT]
    assert captured.out == ""
    assert len(llm.calls) == 0
    _assert_clean_output(captured.out, captured.err, tmp_path)


def test_unencodable_characters_are_replaced_on_a_cp1252_console(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_buffer, err_buffer = io.BytesIO(), io.BytesIO()
    # Strict by default, like a Windows console: only the CLI's own reconfigure can save it.
    out = io.TextIOWrapper(out_buffer, encoding="cp1252", errors="strict", newline="\n")
    err = io.TextIOWrapper(err_buffer, encoding="cp1252", errors="strict", newline="\n")
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)

    llm = FakeLLM([final("surrogate: \ud800 and arrow \u2192 done")])
    code = _run_with_fakes(tmp_path, ["question"], llm)
    out.flush()
    assert code == EXIT_OK
    assert out_buffer.getvalue() == b"surrogate: ? and arrow ? done\n"


def test_no_print_calls_outside_cli() -> None:
    src_dir = Path(__file__).resolve().parent.parent / "src" / "agentic_rag"
    offenders: list[str] = []
    for path in sorted(src_dir.rglob("*.py")):
        if path.name == "cli.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            is_print = (isinstance(func, ast.Name) and func.id == "print") or (
                isinstance(func, ast.Attribute) and func.attr == "print"
            )
            if is_print:
                offenders.append(f"{path.relative_to(src_dir)}:{node.lineno}")
    assert offenders == [], f"Unexpected print calls in: {offenders}"


def test_module_help_subprocess() -> None:
    result = subprocess.run(  # noqa: S603 - fixed argv: the current interpreter and a constant
        [sys.executable, "-m", "agentic_rag", "--help"],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0
    assert "agentic_rag" in result.stdout
    assert result.stderr == ""
