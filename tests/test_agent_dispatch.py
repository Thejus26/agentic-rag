"""Agent tool-dispatch ordering, message snapshots, and real-registry tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agentic_rag.agent import Agent
from agentic_rag.errors import MaxIterationsError
from agentic_rag.models import LLMResponse, ToolRequest, ToolSchema
from agentic_rag.tools import build_default_registry
from agentic_rag.tools.registry import ToolRegistry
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


def _echo_schema() -> ToolSchema:
    return ToolSchema(
        name="echo",
        description="Echo back the provided text.",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
    )


def _make_echo_registry() -> tuple[ToolRegistry, list[str]]:
    seen: list[str] = []

    def echo(args: dict[str, Any]) -> str:
        text = str(args["text"])
        seen.append(text)
        return f"echo:{text}"

    registry = ToolRegistry()
    registry.register(_echo_schema(), echo)
    return registry, seen


def test_one_tool_call_then_answer() -> None:
    registry, _ = _make_echo_registry()
    llm = FakeLLM(
        [
            tool_call("echo", {"text": "alpha"}, id="req_1"),
            final("got alpha"),
        ]
    )
    agent = Agent(
        llm,
        registry,
        system_prompt=SYSTEM_PROMPT,
        max_iterations=5,
        max_observation_chars=8000,
    )

    result = agent.run("say alpha")

    assert result == "got alpha"
    assert len(agent.history) == 4
    assert [m.role for m in agent.history] == ["user", "assistant", "tool", "assistant"]
    assert agent.history[2].tool_call_id == "req_1"
    assert agent.history[2].content == "echo:alpha"
    assert_history_valid(agent.history)


def test_two_tool_requests_in_one_reply_preserve_order() -> None:
    registry, seen = _make_echo_registry()
    llm = FakeLLM(
        [
            tool_calls(
                ToolRequest(id="r1", name="echo", arguments={"text": "first"}),
                ToolRequest(id="r2", name="echo", arguments={"text": "second"}),
                text="calling both",
            ),
            final("done"),
        ]
    )
    agent = Agent(
        llm,
        registry,
        system_prompt=SYSTEM_PROMPT,
        max_iterations=5,
        max_observation_chars=8000,
    )

    assert agent.run("both") == "done"
    assert seen == ["first", "second"]
    assert agent.history[1].content == "calling both"
    assert agent.history[2].tool_call_id == "r1"
    assert agent.history[2].content == "echo:first"
    assert agent.history[3].tool_call_id == "r2"
    assert agent.history[3].content == "echo:second"
    assert_history_valid(agent.history)


def test_three_consecutive_tool_turns_then_answer() -> None:
    registry, seen = _make_echo_registry()
    llm = FakeLLM(
        [
            tool_call("echo", {"text": "1"}, id="c1"),
            tool_call("echo", {"text": "2"}, id="c2"),
            tool_call("echo", {"text": "3"}, id="c3"),
            final("finished"),
        ]
    )
    agent = Agent(
        llm,
        registry,
        system_prompt=SYSTEM_PROMPT,
        max_iterations=5,
        max_observation_chars=8000,
    )

    assert agent.run("three") == "finished"
    assert seen == ["1", "2", "3"]
    assert len(llm.calls) == 4
    # Each call sees exactly the history so far: user, then (assistant, tool) per turn.
    assert [len(call[0]) for call in llm.calls] == [1, 3, 5, 7]
    for sent, _, _ in llm.calls:
        assert sent == agent.history[: len(sent)]
    assert_history_valid(agent.history)


def test_loop_never_calls_llm_more_than_max_iterations() -> None:
    registry, seen = _make_echo_registry()
    llm = FakeLLM([tool_call("echo", {"text": str(i)}, id=f"c{i}") for i in range(5)])
    agent = Agent(
        llm,
        registry,
        system_prompt=SYSTEM_PROMPT,
        max_iterations=2,
        max_observation_chars=8000,
    )

    with pytest.raises(MaxIterationsError):
        agent.run("loop forever")

    assert len(llm.calls) == 2
    assert seen == ["0", "1"]
    assert_history_valid(agent.history)


def test_single_iteration_limit_allows_one_llm_call() -> None:
    registry, _ = _make_echo_registry()
    llm = FakeLLM([final("one shot"), final("never sent")])
    agent = Agent(
        llm,
        registry,
        system_prompt=SYSTEM_PROMPT,
        max_iterations=1,
        max_observation_chars=8000,
    )

    assert agent.run("hi") == "one shot"
    assert len(llm.calls) == 1


def test_exact_messages_schemas_and_system_prompt_per_call() -> None:
    registry, _ = _make_echo_registry()
    llm = FakeLLM(
        [
            LLMResponse(
                text="",
                tool_requests=(ToolRequest(id="c1", name="echo", arguments={"text": "x"}),),
            ),
            final("ok"),
        ]
    )
    agent = Agent(
        llm,
        registry,
        system_prompt=SYSTEM_PROMPT,
        max_iterations=5,
        max_observation_chars=8000,
    )

    agent.run("check")

    expected_schemas = registry.schemas()
    assert len(llm.calls) == 2
    assert llm.calls[0][1] == expected_schemas
    assert llm.calls[1][1] == expected_schemas
    assert llm.calls[0][2] == SYSTEM_PROMPT
    assert llm.calls[1][2] == SYSTEM_PROMPT
    assert len(llm.calls[0][0]) == 1
    assert len(llm.calls[1][0]) == 3
    assert llm.calls[0][0] == agent.history[:1]
    assert llm.calls[1][0] == agent.history[:3]
    assert_history_valid(agent.history)


def test_same_tool_call_requested_twice_executes_twice() -> None:
    registry, seen = _make_echo_registry()
    llm = FakeLLM(
        [
            tool_calls(
                ToolRequest(id="r1", name="echo", arguments={"text": "dup"}),
                ToolRequest(id="r2", name="echo", arguments={"text": "dup"}),
            ),
            final("done"),
        ]
    )
    agent = Agent(
        llm,
        registry,
        system_prompt=SYSTEM_PROMPT,
        max_iterations=5,
        max_observation_chars=8000,
    )

    agent.run("dup")
    assert seen == ["dup", "dup"]
    assert_history_valid(agent.history)


def test_tool_exception_becomes_observation() -> None:
    registry = ToolRegistry()
    llm = FakeLLM([tool_call("missing_tool", {}, id="c1"), final("recovered")])
    agent = Agent(
        llm,
        registry,
        system_prompt=SYSTEM_PROMPT,
        max_iterations=5,
        max_observation_chars=8000,
    )

    assert agent.run("fail") == "recovered"
    tool_msg = next(m for m in agent.history if m.role == "tool")
    assert tool_msg.content.startswith("Error:")
    assert_history_valid(agent.history)


def test_real_default_registry_search_twice_then_answer(tmp_path: Path, corpus: Corpus) -> None:
    settings = make_settings(corpus.root, tmp_path / "index")
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder)
    registry = build_default_registry(settings, embedder, store)
    llm = FakeLLM(
        [
            tool_call("search_documents", {"query": "Q2 budget"}, id="s1"),
            tool_call("search_documents", {"query": "Pinewood Lodge offsite"}, id="s2"),
            final("Summary based on search results."),
        ]
    )
    agent = Agent(
        llm,
        registry,
        system_prompt=SYSTEM_PROMPT,
        max_iterations=5,
        max_observation_chars=settings.max_observation_chars,
    )

    answer = agent.run("Compare the Q2 budget and the Pinewood Lodge offsite")

    assert answer == "Summary based on search results."
    tool_messages = [m for m in agent.history if m.role == "tool"]
    assert [m.tool_call_id for m in tool_messages] == ["s1", "s2"]
    # top_k covers the whole 5-chunk corpus, so both observations list every file. The ranked
    # first hit is what proves each observation answers its own query.
    assert "[1] budget-q2.txt, chunk 0" in tool_messages[0].content
    assert "[1] offsite-plan.txt, chunk 0" in tool_messages[1].content
    # The model's own query text reached the embedder, in order, after the index build.
    assert embedder.calls[-2:] == [("Q2 budget",), ("Pinewood Lodge offsite",)]
    assert_history_valid(agent.history)
