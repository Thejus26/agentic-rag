"""Tests for scripts/ingest.py."""

from __future__ import annotations

import io
import logging
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from agentic_rag.config import load_settings
from agentic_rag.embeddings import EmbeddingClient
from agentic_rag.errors import EmbeddingError, RetrievalIndexError
from agentic_rag.store import SCHEMA_VERSION, IndexMetadata, open_store
from scripts import ingest as ingest_script
from tests.fakes import FakeEmbedder
from tests.helpers import dump_index, make_dir_link

SECRET_KEY = "sk-secret-do-not-print"
DOC_BODY = "TOP_SECRET_DOC_BODY"
QUIET_LIBRARIES = ingest_script.QUIET_LIBRARIES
_OTHER_SETTINGS = (
    "EMBEDDING_API_KEY",
    "MAX_ITERATIONS",
    "MAX_SEARCHES",
    "TOP_K",
    "MAX_CHUNK_CHARS",
    "MAX_OBSERVATION_CHARS",
    "MAX_INGEST_FILE_BYTES",
    "MAX_PDF_PAGES",
    "LLM_TIMEOUT_SECONDS",
    "LLM_MAX_RETRIES",
    "EMBEDDING_TIMEOUT_SECONDS",
    "EMBEDDING_MAX_RETRIES",
    "MAX_RESPONSE_BYTES",
)


@pytest.fixture(autouse=True)
def _isolated_logging_and_dotenv(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep the tests independent of the developer's .env and undo main()'s logging setup.

    main() calls load_settings() with no argument, which merges the project .env under the
    process environment. Blanking .env means only what a test sets can reach the settings.
    main() also reconfigures logging (basicConfig force=True, plus the project logger level).
    """
    monkeypatch.setattr("agentic_rag.config.dotenv_values", lambda *args, **kwargs: {})
    root = logging.getLogger()
    named = [logging.getLogger(n) for n in (ingest_script.PROJECT_LOGGER, *QUIET_LIBRARIES)]
    handlers, root_level = list(root.handlers), root.level
    named_levels = [logger.level for logger in named]
    streams = [(stream, getattr(stream, "errors", None)) for stream in (sys.stdout, sys.stderr)]
    yield
    root.handlers[:] = handlers
    root.setLevel(root_level)
    for logger, saved in zip(named, named_levels, strict=True):
        logger.setLevel(saved)
    for stream, errors in streams:  # main() switches the streams to backslashreplace
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None and errors is not None:
            try:
                reconfigure(errors=errors)
            except (OSError, ValueError):
                pass  # a stream that has since been closed has nothing left to restore


def _set_env(monkeypatch: pytest.MonkeyPatch, corpus_dir: Path, index_dir: Path) -> None:
    monkeypatch.setenv("LLM_API_KEY", SECRET_KEY)
    monkeypatch.setenv("MODEL_NAME", "test-model")
    monkeypatch.setenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    monkeypatch.setenv("CORPUS_DIR", str(corpus_dir))
    monkeypatch.setenv("INDEX_DIR", str(index_dir))
    # Pin these so a developer's .env cannot change what the tests build.
    monkeypatch.setenv("CHUNK_SIZE", "120")
    monkeypatch.setenv("CHUNK_OVERLAP", "20")
    # And clear every other setting so values exported in the developer's shell cannot leak in.
    for name in _OTHER_SETTINGS:
        monkeypatch.delenv(name, raising=False)


def _use_embedder(monkeypatch: pytest.MonkeyPatch, embedder: EmbeddingClient) -> None:
    monkeypatch.setattr(ingest_script, "build_embedding_client", lambda settings: embedder)


def _make_corpus(tmp_path: Path) -> tuple[Path, Path]:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "note.txt").write_text(DOC_BODY, encoding="utf-8")
    (corpus_dir / "empty.txt").write_text("", encoding="utf-8")
    return corpus_dir, tmp_path / "index"


class _RaisingEmbedder(FakeEmbedder):
    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self._error = error

    def embed(self, texts):  # type: ignore[no-untyped-def]
        raise self._error


def test_ingest_script_success_and_no_secret_or_text_leaked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir, index_dir = _make_corpus(tmp_path)
    _set_env(monkeypatch, corpus_dir, index_dir)
    _use_embedder(monkeypatch, FakeEmbedder())

    code = ingest_script.main(["-v"])
    captured = capsys.readouterr()

    assert code == 0
    assert "Indexed 1 files (1 chunks)" in captured.out
    assert "indexed: note.txt" in captured.out
    assert "Skipped 1 files:" in captured.out
    assert "skipped: empty.txt (file is empty)" in captured.out  # the reason is shown
    assert "INFO agentic_rag.ingest.indexer: Indexed note.txt (1 chunks)" in captured.err
    output = captured.out + captured.err
    assert SECRET_KEY not in output
    assert DOC_BODY not in output
    assert str(index_dir) not in output
    assert str(tmp_path) not in output  # neither the corpus nor any other host path


def test_ingest_script_config_error_returns_3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _set_env(monkeypatch, tmp_path / "corpus", tmp_path / "index")
    # The process environment wins over .env, even when empty, so this never reads a real key.
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setattr(
        ingest_script,
        "build_embedding_client",
        lambda settings: pytest.fail("the embedder must not be built after a config error"),
    )

    code = ingest_script.main([])
    captured = capsys.readouterr()

    assert code == 3
    assert "Configuration error:" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""
    assert str(tmp_path) not in captured.err


def test_ingest_script_embedding_error_returns_1_without_leaks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir, index_dir = _make_corpus(tmp_path)
    _set_env(monkeypatch, corpus_dir, index_dir)
    _use_embedder(monkeypatch, _RaisingEmbedder(EmbeddingError("embedder down")))

    code = ingest_script.main([])
    captured = capsys.readouterr()

    assert code == 1
    assert "Ingest error: embedder down" in captured.err
    assert "Traceback" not in captured.err
    assert not index_dir.exists()
    output = captured.out + captured.err
    assert SECRET_KEY not in output
    assert DOC_BODY not in output


def test_ingest_script_ingest_error_returns_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "empty.txt").write_text("", encoding="utf-8")
    _set_env(monkeypatch, corpus_dir, tmp_path / "index")
    _use_embedder(monkeypatch, FakeEmbedder())

    code = ingest_script.main([])
    captured = capsys.readouterr()

    assert code == 1
    assert "Ingest error: no documents could be indexed" in captured.err
    assert "Traceback" not in captured.err
    assert SECRET_KEY not in captured.out + captured.err


def test_ingest_script_retrieval_index_error_returns_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir, index_dir = _make_corpus(tmp_path)
    _set_env(monkeypatch, corpus_dir, index_dir)
    _use_embedder(monkeypatch, FakeEmbedder())

    def fail_to_save(settings, embedder):  # type: ignore[no-untyped-def]
        raise RetrievalIndexError("failed to save the document index")

    monkeypatch.setattr(ingest_script, "ingest_corpus", fail_to_save)
    code = ingest_script.main([])
    captured = capsys.readouterr()

    assert code == 1
    assert "Ingest error: failed to save the document index" in captured.err
    assert "Traceback" not in captured.err


def test_ingest_script_keyboard_interrupt_returns_130(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir, index_dir = _make_corpus(tmp_path)
    _set_env(monkeypatch, corpus_dir, index_dir)
    # Interrupt in the middle of ingestion, not while building the embedder.
    _use_embedder(monkeypatch, _RaisingEmbedder(KeyboardInterrupt()))

    code = ingest_script.main([])
    captured = capsys.readouterr()

    assert code == 130
    assert "Interrupted." in captured.err
    assert "Traceback" not in captured.err
    assert not index_dir.exists()
    assert not index_dir.with_name("index.building").exists()


def test_ingest_script_unexpected_error_returns_1_without_traceback_or_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir, index_dir = _make_corpus(tmp_path)
    _set_env(monkeypatch, corpus_dir, index_dir)
    leak = f"bad vector for {DOC_BODY} at {tmp_path} key {SECRET_KEY}"
    _use_embedder(monkeypatch, _RaisingEmbedder(ValueError(leak)))

    code = ingest_script.main([])
    captured = capsys.readouterr()

    assert code == 1
    assert "Unexpected error (ValueError)" in captured.err
    assert "Traceback" not in captured.err
    output = captured.out + captured.err
    assert DOC_BODY not in output
    assert str(tmp_path) not in output
    assert SECRET_KEY not in output
    assert not index_dir.exists()


def test_ingest_script_very_verbose_enables_debug_logging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir, index_dir = _make_corpus(tmp_path)
    _set_env(monkeypatch, corpus_dir, index_dir)
    _use_embedder(monkeypatch, FakeEmbedder())

    assert ingest_script.main(["-vv"]) == 0
    captured = capsys.readouterr()

    assert logging.getLogger(ingest_script.PROJECT_LOGGER).level == logging.DEBUG
    assert logging.getLogger().level == logging.WARNING  # the root is never lowered
    assert "Indexed 1 files" in captured.out


@pytest.mark.parametrize("flag", ["-v", "-vv"])
def test_ingest_script_verbose_does_not_enable_third_party_logging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: str,
) -> None:
    corpus_dir, index_dir = _make_corpus(tmp_path)
    _set_env(monkeypatch, corpus_dir, index_dir)
    _use_embedder(monkeypatch, FakeEmbedder())

    assert ingest_script.main([flag]) == 0
    capsys.readouterr()

    # Libraries such as httpx can log request URLs at INFO/DEBUG; only our own loggers get -v.
    logging.getLogger("httpx").info("THIRD_PARTY_INFO")
    logging.getLogger("huggingface_hub").debug("THIRD_PARTY_DEBUG")
    logging.getLogger("agentic_rag.probe").info("OWN_INFO")
    err = capsys.readouterr().err
    assert "THIRD_PARTY_INFO" not in err
    assert "THIRD_PARTY_DEBUG" not in err
    assert "OWN_INFO" in err


def test_ingest_script_twice_gives_identical_index_contents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    corpus_dir, index_dir = _make_corpus(tmp_path)
    (corpus_dir / "second.txt").write_text("A second note about budgets.", encoding="utf-8")
    _set_env(monkeypatch, corpus_dir, index_dir)
    _use_embedder(monkeypatch, FakeEmbedder())
    settings = load_settings()
    expected = IndexMetadata(
        embedding_model=FakeEmbedder.model_name,
        dimension=FakeEmbedder().dimension,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        schema_version=SCHEMA_VERSION,
    )

    def snapshot() -> tuple[IndexMetadata, list[tuple[str, str, int | None, int, str]]]:
        store = open_store(index_dir, expected)
        return store.metadata, dump_index(store)

    assert ingest_script.main([]) == 0
    first = snapshot()
    assert ingest_script.main([]) == 0
    second = snapshot()

    assert first == second  # same metadata, same chunks, same chunk IDs
    assert len(first[1]) == 2
    assert not index_dir.with_name("index.building").exists()
    assert not index_dir.with_name("index.old").exists()


def test_ingest_script_very_verbose_debug_output_carries_no_leaks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir, index_dir = _make_corpus(tmp_path)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "secret.txt").write_text("OUTSIDE_SECRET_BODY", encoding="utf-8")
    make_dir_link(corpus_dir / "linked", outside)  # points outside: logged at WARNING
    (corpus_dir / "real").mkdir()
    (corpus_dir / "real" / "inner.txt").write_text("inner note", encoding="utf-8")
    make_dir_link(corpus_dir / "alias", corpus_dir / "real")  # points inside: logged at DEBUG
    _set_env(monkeypatch, corpus_dir, index_dir)
    _use_embedder(monkeypatch, FakeEmbedder())

    assert ingest_script.main(["-vv"]) == 0
    captured = capsys.readouterr()

    # The DEBUG output exists (so the checks below are not vacuous) and names only relative paths.
    assert "DEBUG agentic_rag.ingest.discover: Skipping link inside corpus: alias" in captured.err
    assert "Skipping link pointing outside corpus: linked" in captured.err
    output = captured.out + captured.err
    assert "OUTSIDE_SECRET_BODY" not in output
    assert DOC_BODY not in output
    assert SECRET_KEY not in output
    assert str(tmp_path) not in output


def test_ingest_script_missing_corpus_reports_a_clean_error_without_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    index_dir = tmp_path / "index"
    _set_env(monkeypatch, tmp_path / "no-such-corpus", index_dir)  # a valid key this time
    _use_embedder(monkeypatch, FakeEmbedder())

    code = ingest_script.main([])
    captured = capsys.readouterr()

    assert code == 3  # settings validation rejects a corpus folder that does not exist
    assert "Configuration error:" in captured.err
    assert "Traceback" not in captured.err
    assert str(tmp_path) not in captured.out + captured.err
    assert not index_dir.exists()


def test_ingest_script_survives_file_names_the_console_cannot_encode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "\u0437\u0430\u043c\u0435\u0442\u043a\u0438.txt").write_text(
        "hello", encoding="utf-8"
    )  # a Cyrillic name
    (corpus_dir / "\u043f\u0443\u0441\u0442\u043e.txt").write_text("", encoding="utf-8")
    _set_env(monkeypatch, corpus_dir, tmp_path / "index")
    _use_embedder(monkeypatch, FakeEmbedder())
    # Redirected output on Windows uses the locale code page; model that with an ASCII stream.
    raw_out, raw_err = io.BytesIO(), io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw_out, encoding="ascii"))
    monkeypatch.setattr(sys, "stderr", io.TextIOWrapper(raw_err, encoding="ascii"))

    code = ingest_script.main(["-v"])
    sys.stdout.flush()
    sys.stderr.flush()

    assert code == 0  # the index was written, so a name the console cannot show must not fail it
    printed = raw_out.getvalue().decode("ascii")
    logged = raw_err.getvalue().decode("ascii")
    assert "\\u0437" in printed  # shown escaped instead of raising UnicodeEncodeError
    assert "Unexpected error" not in logged
    assert "Logging error" not in logged
    assert "Skipping" in logged  # the WARNING for the skipped file was written too


def test_ingest_script_sanitizes_log_records_from_other_libraries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir, index_dir = _make_corpus(tmp_path)
    _set_env(monkeypatch, corpus_dir, index_dir)
    _use_embedder(monkeypatch, FakeEmbedder())
    assert ingest_script.main([]) == 0
    capsys.readouterr()

    foreign = logging.getLogger("some_library")
    foreign.warning("bad object\nWARNING forged-line %s", "x\x1b[31m")
    try:
        raise ValueError(str(tmp_path))
    except ValueError:
        foreign.warning("could not parse", exc_info=True)
    logging.getLogger("agentic_rag.probe").warning("own record stays as it is")
    err = capsys.readouterr().err

    lines = err.splitlines()
    assert "WARNING some_library: bad object WARNING forged-line x[31m" in lines  # one line, no ESC
    assert "WARNING some_library: could not parse" in lines
    assert "Traceback" not in err
    assert str(tmp_path) not in err  # the traceback (and its path) was dropped
    assert "WARNING agentic_rag.probe: own record stays as it is" in lines


def test_ingest_script_a_malformed_foreign_log_call_does_not_break_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir, index_dir = _make_corpus(tmp_path)
    _set_env(monkeypatch, corpus_dir, index_dir)
    _use_embedder(monkeypatch, FakeEmbedder())
    assert ingest_script.main([]) == 0
    capsys.readouterr()

    class Unprintable:
        def __str__(self) -> str:
            raise RuntimeError("no string for you")

    foreign = logging.getLogger("some_library")
    # Logging runs filters outside the handler's error handling: neither call may raise.
    foreign.warning("two placeholders %s %s", 1)
    foreign.warning(Unprintable())
    err = capsys.readouterr().err

    assert err.splitlines() == [
        f"WARNING some_library: {ingest_script.UNPRINTABLE_LOG_MESSAGE}",
        f"WARNING some_library: {ingest_script.UNPRINTABLE_LOG_MESSAGE}",
    ]


def test_ingest_script_runs_with_a_closed_stdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    corpus_dir, index_dir = _make_corpus(tmp_path)
    _set_env(monkeypatch, corpus_dir, index_dir)
    _use_embedder(monkeypatch, FakeEmbedder())
    closed = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    closed.close()  # reconfigure() on a closed stream raises ValueError
    monkeypatch.setattr(sys, "stdout", closed)

    # The summary cannot be printed, but the failure must be a clean one-line exit code, not a
    # traceback from the start of main(); and the index is still written.
    code = ingest_script.main([])

    assert code in (0, 1)
    assert (index_dir / "index.db").is_file()


def test_ingest_script_keeps_pypdf_warnings_out_of_the_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir, index_dir = _make_corpus(tmp_path)
    (corpus_dir / "broken.pdf").write_bytes(b"%PDF-1.4\nDOC_BYTES_IN_A_BROKEN_PDF")
    _set_env(monkeypatch, corpus_dir, index_dir)
    _use_embedder(monkeypatch, FakeEmbedder())

    assert ingest_script.main(["-vv"]) == 0
    err = capsys.readouterr().err

    assert "pypdf" not in err  # the loader's own "Skipping broken.pdf" line is what remains
    assert "DOC_BYTES_IN_A_BROKEN_PDF" not in err
    assert "Skipping broken.pdf" in err
    # Warnings are muted, errors from the library are not.
    logging.getLogger("pypdf").warning("a warning")
    logging.getLogger("pypdf").error("an error")
    later = capsys.readouterr().err.splitlines()
    assert later == ["ERROR pypdf: an error"]


def test_ingest_script_long_nested_names_stay_distinguishable_in_the_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir = tmp_path / "corpus"
    nested = corpus_dir / ("d" * 60) / ("e" * 60)
    nested.mkdir(parents=True)
    # Same first 80 characters, different tails: the old 80-character cap made them look equal.
    (nested / "note-one.txt").write_text("first", encoding="utf-8")
    (nested / "note-two.txt").write_text("second", encoding="utf-8")
    _set_env(monkeypatch, corpus_dir, tmp_path / "index")
    _use_embedder(monkeypatch, FakeEmbedder())

    assert ingest_script.main([]) == 0
    out = capsys.readouterr().out

    assert f"{'d' * 60}/{'e' * 60}/note-one.txt" in out
    assert f"{'d' * 60}/{'e' * 60}/note-two.txt" in out
