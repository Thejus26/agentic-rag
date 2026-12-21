"""Agent loop guards: step limits, tool error boundaries, and propagation tests."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from agentic_rag.agent import Agent
from agentic_rag.errors import (
    APIError,
    ConfigError,
    EmbeddingError,
    InvalidArgumentsError,
    LLMTimeoutError,
    MaxIterationsError,
    RateLimitError,
    RetrievalIndexError,
    ToolError,
    ToolExecutionError,
    UnknownToolError,
)
from agentic_rag.models import LLMResponse, ToolRequest, ToolResult, ToolSchema
from agentic_rag.retrieval.format import NO_RESULTS_MESSAGE
from agentic_rag.tools import build_default_registry
from agentic_rag.tools.registry import ToolRegistry
from agentic_rag.tools.search_documents import SEARCH_LIMIT_MESSAGE_TEMPLATE
from tests.conftest import Corpus
from tests.fakes import (
    FakeEmbedder,
    FakeLLM,
    assert_history_valid,
    final,
    tool_call,
    tool_calls,
)
from tests.helpers import build_index, make_settings

SYSTEM_PROMPT = "You are a helpful test assistant."


def _make_agent(
    llm: FakeLLM,
    registry: ToolRegistry,
    *,
    max_iterations: int = 5,
    max_observation_chars: int = 8000,
) -> Agent:
    return Agent(
        llm,
        registry,
        system_prompt=SYSTEM_PROMPT,
        max_iterations=max_iterations,
        max_observation_chars=max_observation_chars,
    )


def _echo_registry(handler: Any | None = None) -> ToolRegistry:
    registry = ToolRegistry()
    schema = ToolSchema(
        name="echo",
        description="Echo text.",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    )

    def _default_handler(arguments: dict[str, Any]) -> str:
        return str(arguments["text"])

    registry.register(schema, handler if handler is not None else _default_handler)
    return registry


_ABS_PATH_PATTERN = re.compile(r"[A-Za-z]:[\\/]|(?<!\w)/(?:Users|home|tmp|var|etc)\b|\\\\")


def _contains_abs_path(text: str, tmp_path: Path) -> bool:
    """Return True if *text* holds a drive path, a common POSIX root, a UNC path or tmp_path."""
    if _ABS_PATH_PATTERN.search(text):
        return True
    return any(
        variant in text for variant in (str(tmp_path), tmp_path.as_posix(), str(tmp_path.resolve()))
    )


def _assert_no_abs_paths(agent: Agent, tmp_path: Path) -> None:
    tool_messages = [m for m in agent.history if m.role == "tool"]
    assert tool_messages, "expected at least one tool observation to check"
    for message in tool_messages:
        assert not _contains_abs_path(message.content, tmp_path), message.content


class _PassthroughErrorRegistry(ToolRegistry):
    """Stub registry that lets retrieval/embedding errors escape directly."""

    def __init__(self, exc: Exception) -> None:
        super().__init__()
        self._exc = exc

    def execute(self, name: str, arguments: object) -> str:
        raise self._exc


def test_max_iterations_raises_with_valid_history() -> None:
    registry = _echo_registry()
    llm = FakeLLM([tool_call("echo", {"text": str(i)}, id=f"c{i}") for i in range(5)])
    agent = _make_agent(llm, registry, max_iterations=3)

    with pytest.raises(MaxIterationsError) as exc_info:
        agent.run("loop forever")

    assert exc_info.value.iterations == 3
    assert len(llm.calls) == 3
    assert_history_valid(agent.history)
    assert agent.history[-1].role == "tool"
    tool_msgs = [m for m in agent.history if m.role == "tool"]
    assert [m.tool_call_id for m in tool_msgs] == ["c0", "c1", "c2"]
    assert [m.content for m in tool_msgs] == ["0", "1", "2"]


def test_retrieval_index_error_from_store_becomes_observation(
    corpus: Corpus, tmp_path: Path
) -> None:
    settings = make_settings(corpus.root, tmp_path / "index")

    store = build_index(corpus.root, FakeEmbedder())

    class _BrokenStore:
        metadata = store.metadata

        def query(self, embedding: Any, top_k: int) -> Any:
            raise RetrievalIndexError("the document index is not available")

    registry = build_default_registry(settings, FakeEmbedder(), _BrokenStore())  # type: ignore[arg-type]
    llm = FakeLLM([tool_call("search_documents", {"query": "pto"}, id="s1"), final("cannot tell")])
    agent = _make_agent(llm, registry)

    assert agent.run("What is PTO?") == "cannot tell"
    tool_msg = llm.calls[1][0][-1]
    assert tool_msg.role == "tool"
    assert "Error: the document index is not available" in tool_msg.content
    _assert_no_abs_paths(agent, tmp_path)


def test_embedding_error_becomes_observation(corpus: Corpus, tmp_path: Path) -> None:
    settings = make_settings(corpus.root, tmp_path / "index")
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder)

    class _FailingEmbedder:
        dimension = embedder.dimension
        model_name = embedder.model_name

        def embed(self, texts: Any) -> Any:
            raise EmbeddingError("embedding service unavailable")

    registry = build_default_registry(settings, _FailingEmbedder(), store)  # type: ignore[arg-type]
    llm = FakeLLM([tool_call("search_documents", {"query": "pto"}, id="s1"), final("sorry")])
    agent = _make_agent(llm, registry)

    assert agent.run("What is PTO?") == "sorry"
    tool_msg = llm.calls[1][0][-1]
    assert tool_msg.role == "tool"
    assert tool_msg.content == "Error: the search service is not available"
    _assert_no_abs_paths(agent, tmp_path)


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (RetrievalIndexError("index missing"), "Error: index missing"),
        (EmbeddingError("embedder down"), "Error: embedder down"),
    ],
)
def test_passthrough_registry_errors_are_caught(
    exc: Exception, expected: str, tmp_path: Path
) -> None:
    registry = _PassthroughErrorRegistry(exc)
    llm = FakeLLM([tool_call("search_documents", {"query": "x"}, id="c1"), final("done")])
    agent = _make_agent(llm, registry)

    assert agent.run("q") == "done"
    tool_msg = llm.calls[1][0][-1]
    assert tool_msg.role == "tool"
    assert tool_msg.content == expected
    _assert_no_abs_paths(agent, tmp_path)


@pytest.mark.parametrize(
    "exc",
    [
        ToolError("tool failed"),
        UnknownToolError("unknown tool 'x'"),
        InvalidArgumentsError("bad arguments"),
        ToolExecutionError("tool 'x' failed (ValueError)"),
        RetrievalIndexError("the document index is not available"),
        EmbeddingError("the search service is not available"),
    ],
)
def test_dispatch_marks_expected_failures_as_errors(exc: Exception) -> None:
    agent = _make_agent(FakeLLM([]), _PassthroughErrorRegistry(exc))
    request = ToolRequest(id="r1", name="anything", arguments={})

    result = agent._dispatch(request)

    assert result == ToolResult(tool_call_id="r1", content=f"Error: {exc}", is_error=True)


def test_dispatch_marks_successful_result_as_not_error() -> None:
    agent = _make_agent(FakeLLM([]), _echo_registry())
    request = ToolRequest(id="r1", name="echo", arguments={"text": "hi"})

    assert agent._dispatch(request) == ToolResult(tool_call_id="r1", content="hi", is_error=False)


def test_dispatch_forwards_registry_message_verbatim(tmp_path: Path) -> None:
    # Redaction is the job of the layer that writes the message (specs 08, 09, 11, 13); the
    # agent adds nothing and removes nothing. This pins that contract: if an upstream error ever
    # carries a path, it reaches the model, so the upstream message tests must keep paths out.
    leaked = RetrievalIndexError(f"cannot read {tmp_path}")
    agent = _make_agent(FakeLLM([]), _PassthroughErrorRegistry(leaked))

    result = agent._dispatch(ToolRequest(id="r1", name="search_documents", arguments={}))

    assert result.content == f"Error: cannot read {tmp_path}"
    assert _contains_abs_path(result.content, tmp_path)
    assert result.is_error is True


def test_abs_path_helper_accepts_fixed_messages_and_rejects_paths(tmp_path: Path) -> None:
    for fixed in ("Error: the document index is not available", "notes/pto.md: 3 results"):
        assert not _contains_abs_path(fixed, tmp_path)
    for leaked in (
        "C:\\Users\\x\\file.txt",
        "D:/data/file.txt",
        "/Users/x/file.txt",
        "/home/x/file.txt",
        "/tmp/x",  # noqa: S108 - sample leaked path for the detector, never opened
        "\\\\server\\share",
        tmp_path.as_posix(),
    ):
        assert _contains_abs_path(leaked, tmp_path), leaked


def test_unknown_tool_becomes_observation(tmp_path: Path) -> None:
    registry = _echo_registry()
    llm = FakeLLM([tool_call("no_such_tool", {"x": 1}, id="u1"), final("recovered")])
    agent = _make_agent(llm, registry)

    assert agent.run("q") == "recovered"
    tool_msg = llm.calls[1][0][-1]
    assert tool_msg.role == "tool"
    assert tool_msg.content == "Error: unknown tool 'no_such_tool'"
    _assert_no_abs_paths(agent, tmp_path)


@pytest.mark.parametrize(
    ("bad_args", "expected"),
    [
        ("not-an-object", "Error: arguments must be a JSON object"),
        (
            {},
            "Error: invalid arguments for 'search_documents': 'query' is a required property",
        ),
        (
            {"query": "pto", "top_k": 999},
            "Error: invalid arguments for 'search_documents': 'top_k' violates 'maximum'",
        ),
    ],
)
def test_malformed_arguments_become_observations(
    corpus: Corpus, tmp_path: Path, bad_args: object, expected: str
) -> None:
    settings = make_settings(corpus.root, tmp_path / "index")
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder)
    registry = build_default_registry(settings, embedder, store)
    llm = FakeLLM([tool_call("search_documents", bad_args, id="b1"), final("fixed")])
    agent = _make_agent(llm, registry)

    assert agent.run("q") == "fixed"
    tool_msg = llm.calls[1][0][-1]
    assert tool_msg.role == "tool"
    assert tool_msg.content == expected
    _assert_no_abs_paths(agent, tmp_path)


def test_model_recovers_after_error() -> None:
    calls: list[str] = []

    def _handler(arguments: dict[str, Any]) -> str:
        text = str(arguments["text"])
        calls.append(text)
        if text == "bad":
            raise ToolError("bad input")
        return f"ok:{text}"

    registry = _echo_registry(_handler)
    llm = FakeLLM(
        [
            tool_call("echo", {"text": "bad"}, id="c1"),
            tool_call("echo", {"text": "good"}, id="c2"),
            final("done"),
        ]
    )
    agent = _make_agent(llm, registry)

    assert agent.run("try") == "done"
    assert calls == ["bad", "good"]
    assert_history_valid(agent.history)
    # The model saw the error observation before it sent the corrected call.
    seen_by_model = llm.calls[1][0][-1]
    assert seen_by_model.role == "tool"
    assert seen_by_model.tool_call_id == "c1"
    assert seen_by_model.content == "Error: bad input"
    assert llm.calls[2][0][-1].content == "ok:good"


def test_mixed_failing_and_succeeding_requests_preserve_order() -> None:
    def _handler(arguments: dict[str, Any]) -> str:
        if arguments["text"] == "fail":
            raise ToolError("boom")
        return "ok"

    registry = _echo_registry(_handler)
    llm = FakeLLM(
        [
            LLMResponse(
                text="",
                tool_requests=(
                    ToolRequest(id="c1", name="echo", arguments={"text": "fail"}),
                    ToolRequest(id="c2", name="echo", arguments={"text": "pass"}),
                ),
            ),
            final("done"),
        ]
    )
    agent = _make_agent(llm, registry)

    assert agent.run("both") == "done"
    tool_msgs = [m for m in agent.history if m.role == "tool"]
    assert len(tool_msgs) == 2
    assert tool_msgs[0].tool_call_id == "c1"
    assert tool_msgs[0].content == "Error: boom"
    assert tool_msgs[1].tool_call_id == "c2"
    assert tool_msgs[1].content == "ok"


def test_no_hit_result_is_a_normal_observation(tmp_path: Path) -> None:
    # An index with no chunks is the reliable way to get zero hits: the in-memory store returns
    # the nearest chunks for any query, so a "nonsense" query on a full index still has hits.
    empty_corpus = tmp_path / "empty-corpus"
    empty_corpus.mkdir()
    settings = make_settings(empty_corpus, tmp_path / "index")
    embedder = FakeEmbedder()
    store = build_index(empty_corpus, embedder)
    assert store.count() == 0
    registry = build_default_registry(settings, embedder, store)
    llm = FakeLLM(
        [tool_call("search_documents", {"query": "anything"}, id="s1"), final("not in the docs")]
    )
    agent = _make_agent(llm, registry)

    assert agent.run("q") == "not in the docs"
    observation = llm.calls[1][0][-1]
    assert observation.role == "tool"
    assert observation.tool_call_id == "s1"
    assert observation.content == NO_RESULTS_MESSAGE
    assert len(llm.calls) == 2
    _assert_no_abs_paths(agent, tmp_path)


def test_search_limit_message_is_a_normal_observation(corpus: Corpus, tmp_path: Path) -> None:
    # Settings take env-style keys; a lowercase keyword would be silently ignored.
    settings = make_settings(corpus.root, tmp_path / "index", MAX_SEARCHES="1")
    assert settings.max_searches == 1
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder)
    registry = build_default_registry(settings, embedder, store)
    llm = FakeLLM(
        [
            tool_call("search_documents", {"query": "pto"}, id="s1"),
            tool_call("search_documents", {"query": "pto policy"}, id="s2"),
            final("answered"),
        ]
    )
    agent = _make_agent(llm, registry)

    assert agent.run("q") == "answered"
    first, second = (m for m in agent.history if m.role == "tool")
    assert first.tool_call_id == "s1"
    assert first.content != NO_RESULTS_MESSAGE
    assert not first.content.startswith("Error:")
    assert second.tool_call_id == "s2"
    assert second.content == SEARCH_LIMIT_MESSAGE_TEMPLATE.format(limit=1)
    # The loop continued: the model saw the limit message and then answered.
    assert llm.calls[2][0][-1].content == SEARCH_LIMIT_MESSAGE_TEMPLATE.format(limit=1)
    assert len(llm.calls) == 3
    _assert_no_abs_paths(agent, tmp_path)


@pytest.mark.parametrize(
    "message", [NO_RESULTS_MESSAGE, SEARCH_LIMIT_MESSAGE_TEMPLATE.format(limit=1)]
)
def test_normal_tool_text_is_not_marked_as_error(message: str) -> None:
    agent = _make_agent(FakeLLM([]), _echo_registry())
    request = ToolRequest(id="r1", name="echo", arguments={"text": message})

    result = agent._dispatch(request)

    assert result.is_error is False
    assert result.content == message


@pytest.mark.parametrize(
    "exc",
    [APIError("api failed"), RateLimitError("rate limited"), LLMTimeoutError("timed out")],
)
def test_llm_errors_propagate_and_restore_history(exc: Exception) -> None:
    registry = _echo_registry()
    llm = FakeLLM([final("hello"), exc])
    agent = _make_agent(llm, registry)

    assert agent.run("first") == "hello"
    before = agent.history

    with pytest.raises(type(exc)):
        agent.run("second")

    assert agent.history == before


@pytest.mark.parametrize(
    "exc",
    [APIError("api failed"), RateLimitError("rate limited"), LLMTimeoutError("timed out")],
)
def test_llm_error_after_tool_round_rolls_back_the_whole_run(exc: Exception) -> None:
    registry = _echo_registry()
    llm = FakeLLM([final("hello"), tool_call("echo", {"text": "x"}, id="c1"), exc])
    agent = _make_agent(llm, registry)
    assert agent.run("first") == "hello"
    before = agent.history

    with pytest.raises(type(exc)):
        agent.run("second")

    # The completed tool round of the failed run is discarded too, not only the last call.
    assert len(llm.calls) == 3
    assert agent.history == before
    assert_history_valid(agent.history)


def test_config_error_propagates_and_keeps_the_user_message() -> None:
    # Pinned behaviour: only LLMError rolls the run back. A ConfigError means the caller must
    # fix settings before any retry, so the history is left as it was when the error occurred.
    registry = _echo_registry()
    llm = FakeLLM([ConfigError("missing key")])
    agent = _make_agent(llm, registry)

    with pytest.raises(ConfigError):
        agent.run("q")

    assert [m.role for m in agent.history] == ["user"]
    assert_history_valid(agent.history)


def test_failed_call_consumes_iteration() -> None:
    registry = _echo_registry()
    llm = FakeLLM([tool_call("unknown", {}, id="u1"), final("never reached")])
    agent = _make_agent(llm, registry, max_iterations=1)

    with pytest.raises(MaxIterationsError) as exc_info:
        agent.run("q")

    assert exc_info.value.iterations == 1
    assert len(llm.calls) == 1
    assert_history_valid(agent.history)


def test_max_iterations_one_executes_tool_before_raising() -> None:
    seen: list[str] = []

    def _handler(arguments: dict[str, Any]) -> str:
        seen.append(str(arguments["text"]))
        return "ran"

    registry = _echo_registry(_handler)
    llm = FakeLLM([tool_call("echo", {"text": "once"}, id="c1")])
    agent = _make_agent(llm, registry, max_iterations=1)

    with pytest.raises(MaxIterationsError) as exc_info:
        agent.run("q")

    assert exc_info.value.iterations == 1
    assert seen == ["once"]
    assert_history_valid(agent.history)


def test_keyboard_interrupt_from_tool_is_not_caught() -> None:
    def _handler(arguments: dict[str, Any]) -> str:
        raise KeyboardInterrupt

    registry = _echo_registry(_handler)
    llm = FakeLLM([tool_call("echo", {"text": "stop"}, id="c1")])
    agent = _make_agent(llm, registry)

    with pytest.raises(KeyboardInterrupt):
        agent.run("q")


def test_interrupt_mid_dispatch_leaves_a_valid_history() -> None:
    # Two requests in one reply; the second one is interrupted. The assistant turn must not be
    # left in the history without its results, or a caller that reuses the Agent after catching
    # Ctrl-C would send an invalid transcript.
    def _handler(arguments: dict[str, Any]) -> str:
        if arguments["text"] == "stop":
            raise KeyboardInterrupt
        return "ok"

    registry = _echo_registry(_handler)
    llm = FakeLLM(
        [
            tool_calls(
                ToolRequest(id="c1", name="echo", arguments={"text": "fine"}),
                ToolRequest(id="c2", name="echo", arguments={"text": "stop"}),
            ),
            final("next answer"),
        ]
    )
    agent = _make_agent(llm, registry)

    with pytest.raises(KeyboardInterrupt):
        agent.run("first")

    assert_history_valid(agent.history)
    assert not any(m.role == "assistant" and m.tool_requests for m in agent.history)

    assert agent.run("next") == "next answer"
    assert_history_valid(llm.calls[-1][0])
    assert_history_valid(agent.history)


def test_history_after_max_iterations_is_accepted_by_later_run() -> None:
    registry = _echo_registry()
    llm = FakeLLM([tool_call("echo", {"text": "x"}, id="c1"), final("recovered next run")])
    agent = _make_agent(llm, registry, max_iterations=1)

    with pytest.raises(MaxIterationsError):
        agent.run("first")

    assert_history_valid(agent.history)
    assert agent.run("second") == "recovered next run"
    assert_history_valid(agent.history)
