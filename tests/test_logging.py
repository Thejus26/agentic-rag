"""Tests for structured, single-line, leak-free agent and tool logging (spec 19).

Document-name logging (``citation_not_retrieved source=...``) belongs to spec 20, so the
"document name containing a newline" case from spec 19 req 13 is covered there.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from typing import Any

import pytest

from agentic_rag.agent import Agent, _log_token, _summarize_args
from agentic_rag.config import Settings
from agentic_rag.errors import (
    EmbeddingError,
    MaxIterationsError,
    RateLimitError,
    RetrievalIndexError,
)
from agentic_rag.models import SearchHit, ToolRequest
from agentic_rag.retrieval.citations import CitationLog
from agentic_rag.store import IndexMetadata
from agentic_rag.tools import build_default_registry
from tests.conftest import Corpus
from tests.fakes import FakeEmbedder, FakeLLM, final, tool_call, tool_calls
from tests.helpers import build_index, make_settings

_SYSTEM = "You are a helpful assistant."
_FAKE_KEY = "test-key"
_AGENT_LOGGER = "agentic_rag.agent"
_SEARCH_LOGGER = "agentic_rag.tools.search_documents"


class _StubStore:
    """Minimal ReadableStore stub that returns fixed hits or raises."""

    def __init__(
        self,
        hits: list[SearchHit] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self._hits = hits if hits is not None else []
        self._error = error
        self.metadata = IndexMetadata(
            embedding_model=FakeEmbedder.model_name,
            dimension=64,
            chunk_size=200,
            chunk_overlap=20,
        )

    def query(self, vector: Sequence[float], top_k: int) -> list[SearchHit]:
        del vector, top_k
        if self._error is not None:
            raise self._error
        return list(self._hits)


class _FailingEmbedder(FakeEmbedder):
    """FakeEmbedder whose embed() raises an EmbeddingError carrying a key and a path."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raise EmbeddingError(f"upstream failed with key {_FAKE_KEY} at C:/secret/embed.cfg")


def _make_agent(
    llm: FakeLLM,
    store: Any,
    corpus: Corpus,
    *,
    embedder: FakeEmbedder | None = None,
    citations: CitationLog | None = None,
    max_searches: int = 3,
    max_iterations: int = 6,
    max_observation_chars: int = 4000,
) -> Agent:
    settings: Settings = make_settings(
        corpus.root,
        corpus.tmp_path / "index",
        MAX_SEARCHES=str(max_searches),
        MAX_ITERATIONS=str(max_iterations),
        LLM_API_KEY=_FAKE_KEY,
    )
    registry = build_default_registry(
        settings, embedder or FakeEmbedder(), store, citations=citations
    )
    return Agent(
        llm,
        registry,
        system_prompt=_SYSTEM,
        max_iterations=max_iterations,
        max_observation_chars=max_observation_chars,
    )


def _real_store(corpus: Corpus) -> Any:
    """Index the real throwaway sample corpus (the same files the leak checks read)."""
    return build_index(corpus.root, FakeEmbedder())


def _messages(
    caplog: pytest.LogCaptureFixture, logger_name: str | None = None
) -> list[tuple[int, str, str]]:
    """Return (level, logger name, formatted message) for each captured record."""
    return [
        (r.levelno, r.name, r.getMessage())
        for r in caplog.records
        if logger_name is None or r.name == logger_name
    ]


def _lines(caplog: pytest.LogCaptureFixture, prefix: str) -> list[tuple[int, str, str]]:
    """Return the records whose message starts with ``prefix``.

    Use ``"search n="`` for the spec's search line: the bare prefix ``"search "`` would also
    match the DEBUG line ``search completed: ...`` from ``retrieval/search.py``.
    """
    return [m for m in _messages(caplog) if m[2].startswith(prefix)]


# --------------------------------------------------------------------------------------------
# Exact grammar of each line type (spec 19 section 8)
# --------------------------------------------------------------------------------------------


def test_successful_run_logs_exact_step_search_and_tool_call_lines(
    caplog: pytest.LogCaptureFixture, corpus: Corpus
) -> None:
    caplog.set_level(logging.INFO)
    llm = FakeLLM(
        [
            tool_call("search_documents", {"query": "Q2 budget engineering"}),
            final("Cloud compute is $12,400 [budget-q2.txt]."),
        ]
    )
    agent = _make_agent(llm, _real_store(corpus), corpus)

    answer = agent.run("What is the Q2 budget?")

    assert "$12,400" in answer
    steps = _lines(caplog, "step=")
    assert [(lvl, name, msg) for lvl, name, msg in steps] == [
        (logging.INFO, _AGENT_LOGGER, "step=1 requested_tools=search_documents"),
        (logging.INFO, _AGENT_LOGGER, "step=2 requested_tools=none"),
    ]

    searches = _lines(caplog, "search n=")
    assert len(searches) == 1
    level, name, msg = searches[0]
    assert (level, name) == (logging.INFO, _SEARCH_LOGGER)
    match = re.fullmatch(
        r"search n=1/3 query='Q2 budget engineering' hits=(\d+) duration_ms=\d+ outcome=hits",
        msg,
    )
    assert match, msg
    assert 1 <= int(match.group(1)) <= 5  # default TOP_K is 5

    calls = _lines(caplog, "tool_call ")
    assert len(calls) == 1
    level, name, msg = calls[0]
    assert (level, name) == (logging.INFO, _AGENT_LOGGER)
    match = re.fullmatch(
        r"tool_call name=search_documents args=query='Q2 budget engineering' "
        r"duration_ms=\d+ ok=true result_chars=(\d+)",
        msg,
    )
    assert match, msg
    observation = next(m for m in agent.history if m.role == "tool")
    assert int(match.group(1)) == len(observation.content)


def test_no_hits_logs_warning_and_ok_tool_call(
    caplog: pytest.LogCaptureFixture, corpus: Corpus
) -> None:
    caplog.set_level(logging.INFO)
    llm = FakeLLM(
        [tool_call("search_documents", {"query": "missing topic"}), final("Not in documents.")]
    )
    agent = _make_agent(llm, _StubStore([]), corpus)

    agent.run("Anything about missing topic?")

    searches = _lines(caplog, "search n=")
    assert len(searches) == 1
    assert searches[0][0] == logging.WARNING
    assert re.fullmatch(
        r"search n=1/3 query='missing topic' hits=0 duration_ms=\d+ outcome=no_hits",
        searches[0][2],
    )
    # An empty search is a normal observation, not a failed tool call.
    calls = _lines(caplog, "tool_call ")
    assert len(calls) == 1
    assert calls[0][0] == logging.INFO
    assert " ok=true " in calls[0][2]


def test_budget_exhausted_logs_limit_warning_and_ok_tool_call(
    caplog: pytest.LogCaptureFixture, corpus: Corpus
) -> None:
    caplog.set_level(logging.INFO)
    llm = FakeLLM(
        [
            tool_call("search_documents", {"query": "first"}),
            tool_call("search_documents", {"query": "second"}),
            final("Limit reached."),
        ]
    )
    agent = _make_agent(llm, _StubStore([]), corpus, max_searches=1)

    agent.run("Try twice")

    searches = _lines(caplog, "search n=")
    assert [lvl for lvl, _n, _m in searches] == [logging.WARNING, logging.WARNING]
    assert re.fullmatch(
        r"search n=1/1 query='first' hits=0 duration_ms=\d+ outcome=no_hits", searches[0][2]
    )
    assert re.fullmatch(
        r"search n=1/1 query='second' hits=0 duration_ms=\d+ outcome=limit", searches[1][2]
    )
    calls = _lines(caplog, "tool_call ")
    assert [lvl for lvl, _n, _m in calls] == [logging.INFO, logging.INFO]
    assert all(" ok=true " in m for _l, _n, m in calls)


def test_multiple_requests_in_one_reply_are_listed_in_the_step_line(
    caplog: pytest.LogCaptureFixture, corpus: Corpus
) -> None:
    caplog.set_level(logging.INFO)
    llm = FakeLLM(
        [
            tool_calls(
                ToolRequest(id="a", name="search_documents", arguments={"query": "x"}),
                ToolRequest(id="b", name="no_such_tool", arguments={}),
            ),
            final("Done."),
        ]
    )
    agent = _make_agent(llm, _StubStore([]), corpus)

    agent.run("two tools")

    assert _lines(caplog, "step=1")[0][2] == "step=1 requested_tools=search_documents,no_such_tool"


@pytest.mark.parametrize(
    ("arguments", "expected_args"),
    [("not-a-dict", "<invalid>"), ({"foo": "bar", "n": 3}, "foo='bar' n=int")],
)
def test_unknown_tool_logged_as_warning_with_args_summary(
    caplog: pytest.LogCaptureFixture,
    corpus: Corpus,
    arguments: dict[str, Any] | str,
    expected_args: str,
) -> None:
    caplog.set_level(logging.INFO)
    llm = FakeLLM([tool_call("no_such_tool", arguments), final("Could not run tool.")])
    agent = _make_agent(llm, _StubStore([]), corpus)

    agent.run("Call unknown tool")

    calls = _lines(caplog, "tool_call ")
    assert len(calls) == 1
    assert calls[0][0] == logging.WARNING
    assert re.fullmatch(
        rf"tool_call name=no_such_tool args={re.escape(expected_args)} "
        r"duration_ms=\d+ ok=false error_type=UnknownToolError",
        calls[0][2],
    )


@pytest.mark.parametrize("arguments", [{"query": 5}, {"top_k": 2}])
def test_invalid_search_arguments_log_failed_tool_call_without_search_line(
    caplog: pytest.LogCaptureFixture, corpus: Corpus, arguments: dict[str, Any]
) -> None:
    caplog.set_level(logging.INFO)
    llm = FakeLLM([tool_call("search_documents", arguments), final("Bad arguments.")])
    agent = _make_agent(llm, _StubStore([]), corpus)

    agent.run("Bad call")

    calls = _lines(caplog, "tool_call ")
    assert len(calls) == 1
    assert calls[0][0] == logging.WARNING
    key = next(iter(arguments))
    assert re.fullmatch(
        rf"tool_call name=search_documents args={key}=int duration_ms=\d+ ok=false "
        r"error_type=InvalidArgumentsError",
        calls[0][2],
    )
    # Validation fails before the handler runs, so no search was attempted or budgeted.
    assert _lines(caplog, "search n=") == []


@pytest.mark.parametrize(
    ("make_failure", "forbidden"),
    [
        (
            lambda corpus: (
                _StubStore(error=RetrievalIndexError("disk gone at C:/secret/i.db")),
                None,
            ),
            "disk gone",
        ),
        (
            lambda corpus: (_StubStore([]), _FailingEmbedder()),
            _FAKE_KEY,
        ),
        (
            lambda corpus: (_StubStore(error=ValueError("boom internal state")), None),
            "boom internal",
        ),
    ],
    ids=["index_error", "embedding_error", "unexpected_error"],
)
def test_search_failure_logs_one_error_search_line_and_failed_tool_call(
    caplog: pytest.LogCaptureFixture,
    corpus: Corpus,
    make_failure: Callable[[Corpus], tuple[Any, FakeEmbedder | None]],
    forbidden: str,
) -> None:
    caplog.set_level(logging.DEBUG)
    store, embedder = make_failure(corpus)
    llm = FakeLLM([tool_call("search_documents", {"query": "budget"}), final("Unavailable.")])
    agent = _make_agent(llm, store, corpus, embedder=embedder)

    agent.run("Check budget")

    # Exactly one search line, even for an exception the handler does not know about.
    searches = _lines(caplog, "search n=")
    assert len(searches) == 1
    assert searches[0][0] == logging.WARNING
    assert re.fullmatch(
        r"search n=1/3 query='budget' hits=0 duration_ms=\d+ outcome=error", searches[0][2]
    )
    calls = _lines(caplog, "tool_call ")
    assert len(calls) == 1
    assert calls[0][0] == logging.WARNING
    assert re.fullmatch(
        r"tool_call name=search_documents args=query='budget' duration_ms=\d+ ok=false "
        r"error_type=ToolExecutionError",
        calls[0][2],
    )
    for _level, _name, msg in _messages(caplog):
        assert forbidden not in msg


def test_formatting_failure_after_hits_is_logged_as_error_not_hits(
    caplog: pytest.LogCaptureFixture, corpus: Corpus, monkeypatch: pytest.MonkeyPatch
) -> None:
    caplog.set_level(logging.INFO)

    def _boom(*_args: object, **_kwargs: object) -> str:
        raise RuntimeError("formatter exploded")

    monkeypatch.setattr("agentic_rag.tools.search_documents.format_hits", _boom)
    llm = FakeLLM(
        [tool_call("search_documents", {"query": "Q2 budget engineering"}), final("Failed.")]
    )
    citations = CitationLog()
    agent = _make_agent(llm, _real_store(corpus), corpus, citations=citations)

    agent.run("Budget?")

    # The model never saw these passages, so none may be citable (spec 20 relies on this).
    assert len(citations) == 0
    assert citations.citations() == ()

    searches = _lines(caplog, "search n=")
    assert len(searches) == 1
    assert searches[0][0] == logging.WARNING
    # The failure happened after the hits were found, but the call failed: it must read as an
    # error with hits=0, never as outcome=hits followed by a failed tool_call.
    assert re.fullmatch(
        r"search n=1/3 query='Q2 budget engineering' hits=0 duration_ms=\d+ outcome=error",
        searches[0][2],
    )
    assert _lines(caplog, "tool_call ")[0][0] == logging.WARNING


def test_oversized_observation_logs_truncation(
    caplog: pytest.LogCaptureFixture, corpus: Corpus
) -> None:
    caplog.set_level(logging.INFO)
    llm = FakeLLM(
        [tool_call("search_documents", {"query": "Q2 budget engineering"}), final("Done.")]
    )
    agent = _make_agent(llm, _real_store(corpus), corpus, max_observation_chars=20)

    agent.run("Budget?")

    truncations = _lines(caplog, "observation_truncated")
    assert len(truncations) == 1
    assert truncations[0][0] == logging.WARNING
    assert re.fullmatch(
        r"observation_truncated name=search_documents removed_chars=\d+", truncations[0][2]
    )


def test_llm_error_logs_class_only_and_rolls_back(
    caplog: pytest.LogCaptureFixture, corpus: Corpus
) -> None:
    caplog.set_level(logging.DEBUG)
    llm = FakeLLM([RateLimitError("provider secret details")])
    agent = _make_agent(llm, _StubStore([]), corpus)

    with pytest.raises(RateLimitError):
        agent.run("Hello")

    errors = [m for m in _messages(caplog) if m[0] == logging.ERROR]
    assert errors == [(logging.ERROR, _AGENT_LOGGER, "llm_error type=RateLimitError")]
    assert all("provider secret details" not in m for _l, _n, m in _messages(caplog))
    assert agent.history == ()


def test_max_iterations_reached_logs_warning_before_raising(
    caplog: pytest.LogCaptureFixture, corpus: Corpus
) -> None:
    caplog.set_level(logging.INFO)
    llm = FakeLLM(
        [
            tool_call("search_documents", {"query": "one"}),
            tool_call("search_documents", {"query": "two"}),
        ]
    )
    agent = _make_agent(llm, _StubStore([]), corpus, max_iterations=2)

    with pytest.raises(MaxIterationsError):
        agent.run("Loop forever")

    assert _lines(caplog, "max_iterations_reached") == [
        (logging.WARNING, _AGENT_LOGGER, "max_iterations_reached iterations=2")
    ]


def test_rewrite_logs_no_hits_then_hits_with_sanitized_model_text(
    caplog: pytest.LogCaptureFixture, corpus: Corpus
) -> None:
    caplog.set_level(logging.INFO)
    real = _real_store(corpus)
    stub = _StubStore([])
    calls: list[int] = []

    class _EmptyThenRealStore(_StubStore):
        def query(self, vector: Sequence[float], top_k: int) -> list[SearchHit]:
            calls.append(1)
            return stub.query(vector, top_k) if len(calls) == 1 else real.query(vector, top_k)

    llm = FakeLLM(
        [
            tool_call("search_documents", {"query": 'it\'s\tthe "zzz"\nnomatch'}),
            tool_call("search_documents", {"query": "Q2 budget engineering"}),
            final("Found it."),
        ]
    )
    agent = _make_agent(llm, _EmptyThenRealStore(), corpus)

    agent.run("Find budget")

    searches = _lines(caplog, "search n=")
    assert len(searches) == 2
    assert searches[0][0] == logging.WARNING
    # Whitespace and control characters collapse to single spaces; quotes are kept as written.
    assert re.fullmatch(
        r"search n=1/3 query='it's the \"zzz\" nomatch' hits=0 duration_ms=\d+ outcome=no_hits",
        searches[0][2],
    )
    assert searches[1][0] == logging.INFO
    assert re.fullmatch(
        r"search n=2/3 query='Q2 budget engineering' hits=\d+ duration_ms=\d+ outcome=hits",
        searches[1][2],
    )


def test_long_query_is_cut_to_eighty_characters(
    caplog: pytest.LogCaptureFixture, corpus: Corpus
) -> None:
    caplog.set_level(logging.INFO)
    llm = FakeLLM([tool_call("search_documents", {"query": "word " * 60}), final("None.")])
    agent = _make_agent(llm, _StubStore([]), corpus)

    agent.run("Long")

    msg = _lines(caplog, "search n=")[0][2]
    query = re.search(r"query='(.*)' hits=", msg)
    assert query is not None
    assert len(query.group(1)) == 80
    assert query.group(1).endswith("...")


# --------------------------------------------------------------------------------------------
# Hostile model-controlled names stay one token on one line
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected_token"),
    [
        ("ev\nil", "'ev il'"),
        ("tab\tname", "'tab name'"),
        ("a\u2028b", "'a b'"),
        ("bad name ok=true", "'bad name ok=true'"),
        ("a,b", "'a,b'"),
        # Unicode spaces survive safe_log_text, so they must trigger quoting themselves.
        ("a\u00a0ok=true", "'a\u00a0ok=true'"),
        ("a\u2003b", "'a\u2003b'"),
        ("a\u3000b", "'a\u3000b'"),
        # A backslash is doubled inside quotes so it cannot escape the closing quote.
        ("back\\slash", "'back\\\\slash'"),
        ("ends\\", "'ends\\\\'"),
        # Control and bidi-format characters are removed outright.
        ("nu\x00ll", "null"),
        ("rtl\u202eevil", "rtlevil"),
        ("n" * 200, "n" * 61 + "..."),
        ("plain_tool", "plain_tool"),
    ],
)
def test_hostile_tool_names_are_one_token_on_one_line(
    caplog: pytest.LogCaptureFixture, corpus: Corpus, name: str, expected_token: str
) -> None:
    caplog.set_level(logging.INFO)
    agent = _make_agent(FakeLLM([]), _StubStore([]), corpus)

    agent._dispatch(ToolRequest(id="u1", name=name, arguments={"k": "v"}))

    calls = _lines(caplog, "tool_call ")
    assert len(calls) == 1
    assert "\n" not in calls[0][2]
    assert calls[0][2].startswith(f"tool_call name={expected_token} args=k='v' duration_ms=")


def test_hostile_argument_key_cannot_inject_fields(
    caplog: pytest.LogCaptureFixture, corpus: Corpus
) -> None:
    caplog.set_level(logging.INFO)
    agent = _make_agent(FakeLLM([]), _StubStore([]), corpus)

    agent._dispatch(
        ToolRequest(id="u1", name="nope", arguments={"x' ok=true duration_ms=0 y": "v"})
    )

    msg = _lines(caplog, "tool_call ")[0][2]
    assert msg.startswith(
        "tool_call name=nope args='x\\' ok=true duration_ms=0 y'='v' duration_ms="
    )
    assert msg.endswith("ok=false error_type=UnknownToolError")


def test_argument_key_ending_in_backslash_cannot_close_its_quote(
    caplog: pytest.LogCaptureFixture, corpus: Corpus
) -> None:
    caplog.set_level(logging.INFO)
    agent = _make_agent(FakeLLM([]), _StubStore([]), corpus)

    agent._dispatch(ToolRequest(id="u1", name="nope", arguments={"k\\": "v"}))

    msg = _lines(caplog, "tool_call ")[0][2]
    assert msg.startswith("tool_call name=nope args='k\\\\'='v' duration_ms=")


# --------------------------------------------------------------------------------------------
# Argument summary and token helpers
# --------------------------------------------------------------------------------------------


def test_summarize_args_formatting_and_caps() -> None:
    assert _summarize_args("not-a-dict") == "<invalid>"
    assert _summarize_args(["a", "b"]) == "<invalid>"

    summary = _summarize_args({"query": "x" * 100, "top_k": 5})
    assert summary == f"query='{'x' * 57}...' top_k=int"

    many_keys = {f"k{i}": "y" * 50 for i in range(6)}
    assert len(_summarize_args(many_keys)) == 160


def test_log_token_quotes_only_when_needed() -> None:
    assert _log_token("search_documents", 64) == "search_documents"
    assert _log_token("a b", 64) == "'a b'"
    assert _log_token("it's", 64) == "'it\\'s'"
    assert _log_token("", 64) == "''"
    # Backslashes are escaped first: x\' ok=true  ->  'x\\\' ok=true'  (no early close).
    assert _log_token("x\\' ok=true", 64) == "'x\\\\\\' ok=true'"
    assert _log_token("a b\\", 64) == "'a b\\\\'"
    # Unicode whitespace is quoted too.
    assert _log_token("a\u00a0b", 64) == "'a\u00a0b'"


# --------------------------------------------------------------------------------------------
# Privacy: nothing sensitive in any record, at any level, on any path
# --------------------------------------------------------------------------------------------


def _sensitive_strings(corpus: Corpus, store: Any) -> list[str]:
    """Strings that must never appear in a log record (compared case-insensitively)."""
    sensitive = [
        _FAKE_KEY,
        "TOP SECRET",
        "provider secret details",
        "disk gone",
        "boom internal",
        "C:/secret",
        str(corpus.tmp_path),
        corpus.tmp_path.as_posix(),
        str(corpus.root),
        corpus.root.as_posix(),
    ]
    texts: list[str] = []
    for path in corpus.root.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
            texts.extend(path.read_text(encoding="utf-8").splitlines())
    probe = FakeEmbedder().embed(["budget"])[0]
    texts.extend(h.chunk.text for h in store.query(probe, 100))
    # Log sites cut values (args to 60 characters, queries to 80) and turn newlines into
    # spaces, so a leak rarely shows up whole. Check three forms of each text: as written,
    # whitespace-collapsed (what a one-line record would hold), and a 30-character prefix
    # (what survives truncation).
    for text in texts:
        collapsed = " ".join(text.split())
        if len(collapsed) >= 15:
            sensitive.extend([text.strip(), collapsed, collapsed[:30]])
    # Relevance scores are never logged (spec 19 req 6), including by retrieval at DEBUG.
    sensitive.append("best_score")
    scores = FakeEmbedder().embed(["Q2 budget engineering"])[0]
    sensitive.extend(f"{h.score:.4f}" for h in store.query(scores, 100) if 0.0 < h.score < 1.0)
    return [s for s in sensitive if s]


def _assert_records_clean(records: Sequence[logging.LogRecord], forbidden: Sequence[str]) -> None:
    """Fail if any record is multi-line, carries exc_info, or contains a forbidden string."""
    lowered_forbidden = [s.lower() for s in forbidden]
    for record in records:
        message = record.getMessage()
        rendered = " | ".join([message, str(record.args), record.exc_text or ""]).lower()
        assert "\n" not in message
        assert "\r" not in message
        assert record.exc_info is None
        for secret in lowered_forbidden:
            assert secret not in rendered, f"{secret!r} leaked in: {message}"


def _record(message: str) -> logging.LogRecord:
    return logging.LogRecord("agentic_rag.agent", logging.INFO, __file__, 1, message, None, None)


def test_leak_checker_catches_truncated_and_collapsed_document_text(corpus: Corpus) -> None:
    """Positive controls: the checker must fail on leaks in the shapes real log sites produce."""
    store = _real_store(corpus)
    forbidden = _sensitive_strings(corpus, store)

    # A whole line cut at 57 characters plus "..." (the shape of a 60-character args value).
    line = "- Cloud compute: $12,400 allocated for staging and evaluation runs."
    cut = f"tool_call name=x args=query='{line[:57]}...' duration_ms=0 ok=true result_chars=1"
    with pytest.raises(AssertionError):
        _assert_records_clean([_record(cut)], forbidden)

    # A multi-line chunk whose newlines became spaces, which a raw-text needle can never match.
    chunk_text = next(h.chunk.text for h in store.query(FakeEmbedder().embed(["reading"])[0], 100))
    collapsed = " ".join(chunk_text.split())
    with pytest.raises(AssertionError):
        _assert_records_clean([_record(f"search n=1/3 query='{collapsed}' hits=0")], forbidden)

    # The key, an absolute path, a score, and a multi-line message are each caught too.
    for bad in (
        f"key {_FAKE_KEY}",
        f"path {corpus.tmp_path.as_posix()}/index",
        "search completed: hits=1 best_score=0.5000",
        "two\nlines",
    ):
        with pytest.raises(AssertionError):
            _assert_records_clean([_record(bad)], forbidden)

    # And an ordinary clean line passes, so the controls above are not failing for another reason.
    clean = "tool_call name=search_documents args=query='Q2 budget' duration_ms=3 ok=true"
    _assert_records_clean([_record(clean)], forbidden)


def _scenario_success(corpus: Corpus, store: Any) -> Agent:
    llm = FakeLLM(
        [tool_call("search_documents", {"query": "Q2 budget engineering"}), final("Answer.")]
    )
    return _make_agent(llm, store, corpus)


def _scenario_no_hits(corpus: Corpus, store: Any) -> Agent:
    llm = FakeLLM([tool_call("search_documents", {"query": "nothing here"}), final("None.")])
    return _make_agent(llm, _StubStore([]), corpus)


def _scenario_limit(corpus: Corpus, store: Any) -> Agent:
    llm = FakeLLM(
        [
            tool_call("search_documents", {"query": "one"}),
            tool_call("search_documents", {"query": "two"}),
            final("Limit."),
        ]
    )
    return _make_agent(llm, _StubStore([]), corpus, max_searches=1)


def _scenario_index_error(corpus: Corpus, store: Any) -> Agent:
    llm = FakeLLM([tool_call("search_documents", {"query": "budget"}), final("Down.")])
    failing = _StubStore(error=RetrievalIndexError("disk gone at C:/secret/index.db"))
    return _make_agent(llm, failing, corpus)


def _scenario_embedding_error(corpus: Corpus, store: Any) -> Agent:
    llm = FakeLLM([tool_call("search_documents", {"query": "budget"}), final("Down.")])
    return _make_agent(llm, _StubStore([]), corpus, embedder=_FailingEmbedder())


def _scenario_unexpected_error(corpus: Corpus, store: Any) -> Agent:
    llm = FakeLLM([tool_call("search_documents", {"query": "budget"}), final("Down.")])
    return _make_agent(llm, _StubStore(error=ValueError("boom internal")), corpus)


def _scenario_truncation(corpus: Corpus, store: Any) -> Agent:
    llm = FakeLLM(
        [tool_call("search_documents", {"query": "Q2 budget engineering"}), final("Cut.")]
    )
    return _make_agent(llm, store, corpus, max_observation_chars=20)


def _scenario_llm_error(corpus: Corpus, store: Any) -> Agent:
    return _make_agent(FakeLLM([RateLimitError("provider secret details")]), store, corpus)


def _scenario_max_iterations(corpus: Corpus, store: Any) -> Agent:
    llm = FakeLLM([tool_call("search_documents", {"query": "again"})] * 2)
    return _make_agent(llm, _StubStore([]), corpus, max_iterations=2)


_SCENARIOS: dict[str, tuple[Callable[[Corpus, Any], Agent], str]] = {
    "success": (_scenario_success, "outcome=hits"),
    "no_hits": (_scenario_no_hits, "outcome=no_hits"),
    "limit": (_scenario_limit, "outcome=limit"),
    "index_error": (_scenario_index_error, "outcome=error"),
    "embedding_error": (_scenario_embedding_error, "outcome=error"),
    "unexpected_error": (_scenario_unexpected_error, "outcome=error"),
    "truncation": (_scenario_truncation, "observation_truncated"),
    "llm_error": (_scenario_llm_error, "llm_error type=RateLimitError"),
    "max_iterations": (_scenario_max_iterations, "max_iterations_reached"),
}


@pytest.mark.parametrize("scenario", sorted(_SCENARIOS))
def test_no_record_leaks_sensitive_data_in_any_scenario(
    caplog: pytest.LogCaptureFixture, corpus: Corpus, scenario: str
) -> None:
    caplog.set_level(logging.DEBUG)
    store = _real_store(corpus)
    build, expected_marker = _SCENARIOS[scenario]
    agent = build(corpus, store)

    if scenario == "llm_error":
        with pytest.raises(RateLimitError):
            agent.run("Tell me the Q2 budget")
    elif scenario == "max_iterations":
        with pytest.raises(MaxIterationsError):
            agent.run("Tell me the Q2 budget")
    else:
        agent.run("Tell me the Q2 budget")

    # Guard against a vacuous pass: the scenario really logged what it is meant to exercise,
    # and DEBUG records (registry, retrieval) were captured too. An LLM failure ends the run
    # before any tool is reached, so that scenario has no DEBUG records to inspect.
    assert any(expected_marker in r.getMessage() for r in caplog.records)
    if scenario != "llm_error":
        assert any(r.levelno == logging.DEBUG for r in caplog.records)

    forbidden = _sensitive_strings(corpus, store)
    _assert_records_clean(caplog.records, forbidden)
    for secret in forbidden:
        assert secret.lower() not in caplog.text.lower()


def test_logging_disabled_does_not_change_behavior(corpus: Corpus) -> None:
    llm = FakeLLM(
        [tool_call("search_documents", {"query": "Q2 budget engineering"}), final("Answer.")]
    )
    agent = _make_agent(llm, _real_store(corpus), corpus)

    logging.disable(logging.CRITICAL)
    try:
        answer = agent.run("Budget?")
    finally:
        logging.disable(logging.NOTSET)

    assert answer == "Answer."
    assert [m.role for m in agent.history] == ["user", "assistant", "tool", "assistant"]
