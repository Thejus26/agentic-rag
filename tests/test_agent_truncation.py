"""Tests for bounded tool observations and truncation logging in Agent."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import pytest

from agentic_rag import agent as agent_module
from agentic_rag.agent import Agent, _truncate
from agentic_rag.errors import ToolExecutionError
from agentic_rag.models import ToolRequest, ToolResult, ToolSchema
from agentic_rag.text import TRUNCATION_MARKER_TEMPLATE as MARKER_TEMPLATE
from agentic_rag.tools import build_default_registry
from agentic_rag.tools.registry import ToolRegistry
from tests.conftest import Corpus
from tests.fakes import FakeEmbedder, FakeLLM, assert_history_valid, final, tool_call
from tests.helpers import build_index, make_settings

SYSTEM_PROMPT = "You are a helpful test assistant."


def test_agent_marker_template_matches_text_module() -> None:
    # agent.py duplicates the template on purpose (it must not import tool modules).
    assert agent_module._TRUNCATION_MARKER_TEMPLATE == MARKER_TEMPLATE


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


def _make_echo_registry(output: str) -> ToolRegistry:
    def echo(_args: dict[str, Any]) -> str:
        return output

    registry = ToolRegistry()
    registry.register(_echo_schema(), echo)
    return registry


def _make_failing_registry(message: str) -> ToolRegistry:
    def echo(_args: dict[str, Any]) -> str:
        raise ToolExecutionError(message)

    registry = ToolRegistry()
    registry.register(_echo_schema(), echo)
    return registry


@pytest.mark.parametrize(
    ("length", "expect_truncated"),
    [
        (9, False),
        (10, False),
        (11, True),
    ],
)
def test_boundary_lengths_max_minus_one_max_max_plus_one(
    length: int, expect_truncated: bool
) -> None:
    max_chars = 10
    text = "a" * length
    registry = _make_echo_registry(text)
    llm = FakeLLM([tool_call("echo", {"text": "go"}, id="t1"), final("done")])
    agent = Agent(
        llm,
        registry,
        system_prompt=SYSTEM_PROMPT,
        max_iterations=5,
        max_observation_chars=max_chars,
    )

    agent.run("go")

    tool_msg = next(m for m in agent.history if m.role == "tool")
    if expect_truncated:
        assert tool_msg.content == text[:max_chars] + MARKER_TEMPLATE.format(n=length - max_chars)
    else:
        assert tool_msg.content == text
        assert "truncated" not in tool_msg.content
    assert_history_valid(agent.history)


def test_one_million_char_output_is_truncated_with_exact_count() -> None:
    max_chars = 100
    total = 1_000_000
    text = "z" * total
    registry = _make_echo_registry(text)
    llm = FakeLLM([tool_call("echo", {"text": "go"}, id="t1"), final("done")])
    agent = Agent(
        llm,
        registry,
        system_prompt=SYSTEM_PROMPT,
        max_iterations=5,
        max_observation_chars=max_chars,
    )

    agent.run("go")

    tool_msg = next(m for m in agent.history if m.role == "tool")
    expected_removed = total - max_chars
    assert tool_msg.content == text[:max_chars] + MARKER_TEMPLATE.format(n=expected_removed)
    assert_history_valid(agent.history)


def test_history_and_next_llm_call_carry_truncated_text() -> None:
    max_chars = 12
    text = "0123456789abcdefghijklmnopqrstuvwxyz"
    registry = _make_echo_registry(text)
    llm = FakeLLM([tool_call("echo", {"text": "go"}, id="t1"), final("done")])
    agent = Agent(
        llm,
        registry,
        system_prompt=SYSTEM_PROMPT,
        max_iterations=5,
        max_observation_chars=max_chars,
    )

    agent.run("go")

    expected = text[:max_chars] + MARKER_TEMPLATE.format(n=len(text) - max_chars)
    history_tool_msg = next(m for m in agent.history if m.role == "tool")
    assert history_tool_msg.content == expected
    assert history_tool_msg.content != text

    second_call_messages = llm.calls[1][0]
    sent_tool_msg = next(m for m in second_call_messages if m.role == "tool")
    assert sent_tool_msg.content == expected
    assert sent_tool_msg.content != text
    assert_history_valid(agent.history)


@pytest.mark.parametrize(
    ("max_chars", "total"),
    [
        (5, 6),
        (5, 50),
        (20, 123),
        (1, 10),
    ],
)
def test_marker_n_equals_removed_count(max_chars: int, total: int) -> None:
    text = "m" * total
    registry = _make_echo_registry(text)
    llm = FakeLLM([tool_call("echo", {"text": "go"}, id="t1"), final("done")])
    agent = Agent(
        llm,
        registry,
        system_prompt=SYSTEM_PROMPT,
        max_iterations=5,
        max_observation_chars=max_chars,
    )

    agent.run("go")

    tool_msg = next(m for m in agent.history if m.role == "tool")
    expected_marker = MARKER_TEMPLATE.format(n=total - max_chars)
    assert tool_msg.content.endswith(expected_marker)
    assert len(tool_msg.content) == max_chars + len(expected_marker)


def test_overlong_error_message_is_truncated_and_keeps_prefix_and_flag() -> None:
    max_chars = 25
    big_detail = "x" * 200
    full_error = f"Error: {big_detail}"
    registry = _make_failing_registry(big_detail)
    llm = FakeLLM([tool_call("echo", {"text": "go"}, id="t1"), final("recovered")])
    agent = Agent(
        llm,
        registry,
        system_prompt=SYSTEM_PROMPT,
        max_iterations=5,
        max_observation_chars=max_chars,
    )

    assert agent.run("go") == "recovered"

    tool_msg = next(m for m in agent.history if m.role == "tool")
    assert tool_msg.content.startswith("Error: ")
    assert tool_msg.content == full_error[:max_chars] + MARKER_TEMPLATE.format(
        n=len(full_error) - max_chars
    )
    assert_history_valid(agent.history)


def test_dispatch_truncated_error_keeps_is_error_flag() -> None:
    max_chars = 25
    big_detail = "x" * 200
    full_error = f"Error: {big_detail}"
    agent = Agent(
        FakeLLM([]),
        _make_failing_registry(big_detail),
        system_prompt=SYSTEM_PROMPT,
        max_iterations=5,
        max_observation_chars=max_chars,
    )

    result = agent._dispatch(ToolRequest(id="e1", name="echo", arguments={"text": "go"}))

    assert result == ToolResult(
        tool_call_id="e1",
        content=full_error[:max_chars] + MARKER_TEMPLATE.format(n=len(full_error) - max_chars),
        is_error=True,
    )


def test_dispatch_truncated_success_keeps_is_error_false() -> None:
    max_chars = 10
    text = "s" * 30
    agent = Agent(
        FakeLLM([]),
        _make_echo_registry(text),
        system_prompt=SYSTEM_PROMPT,
        max_iterations=5,
        max_observation_chars=max_chars,
    )

    result = agent._dispatch(ToolRequest(id="o1", name="echo", arguments={"text": "go"}))

    assert result == ToolResult(
        tool_call_id="o1",
        content=text[:max_chars] + MARKER_TEMPLATE.format(n=len(text) - max_chars),
        is_error=False,
    )


def test_warning_logged_only_when_truncated_without_observation_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_payload = "SENSITIVE_OBS_TEXT_12345"
    max_chars = 10
    registry = _make_echo_registry(secret_payload)
    llm = FakeLLM([tool_call("echo", {"text": "go"}, id="t1"), final("done")])
    agent = Agent(
        llm,
        registry,
        system_prompt=SYSTEM_PROMPT,
        max_iterations=5,
        max_observation_chars=max_chars,
    )

    with caplog.at_level(logging.WARNING, logger="agentic_rag.agent"):
        agent.run("go")

    expected_removed = len(secret_payload) - max_chars
    records = [
        r
        for r in caplog.records
        if r.name == "agentic_rag.agent" and r.getMessage().startswith("observation_truncated ")
    ]
    assert len(records) == 1
    record = records[0]
    assert record.levelno == logging.WARNING
    assert record.message == f"observation_truncated name=echo removed_chars={expected_removed}"
    assert secret_payload not in record.message
    assert secret_payload[:max_chars] not in record.message

    # Unchanged observation produces no warning.
    caplog.clear()
    short_registry = _make_echo_registry("short")
    short_llm = FakeLLM([tool_call("echo", {"text": "go"}, id="t2"), final("done")])
    short_agent = Agent(
        short_llm,
        short_registry,
        system_prompt=SYSTEM_PROMPT,
        max_iterations=5,
        max_observation_chars=max_chars,
    )
    with caplog.at_level(logging.WARNING, logger="agentic_rag.agent"):
        short_agent.run("go")
    assert [r for r in caplog.records if r.name == "agentic_rag.agent"] == []


def test_warning_sanitizes_model_controlled_tool_name(
    caplog: pytest.LogCaptureFixture,
) -> None:
    agent = Agent(
        FakeLLM([]),
        _make_echo_registry("unused"),
        system_prompt=SYSTEM_PROMPT,
        max_iterations=5,
        max_observation_chars=5,
    )

    with caplog.at_level(logging.WARNING, logger="agentic_rag.agent"):
        result = agent._dispatch(ToolRequest(id="u1", name="ev\nil", arguments={}))

    assert result.is_error is True
    records = [
        r
        for r in caplog.records
        if r.name == "agentic_rag.agent" and r.getMessage().startswith("observation_truncated ")
    ]
    assert len(records) == 1
    message = records[0].getMessage()
    assert "\n" not in message
    # A name with a space is single-quoted so it stays one token (spec 19 grammar).
    assert message.startswith("observation_truncated name='ev il' removed_chars=")


def test_real_default_registry_search_observation_truncated(tmp_path: Path, corpus: Corpus) -> None:
    settings = make_settings(corpus.root, tmp_path / "index")
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder)
    registry = build_default_registry(settings, embedder, store)
    llm = FakeLLM(
        [
            tool_call("search_documents", {"query": "Q2 budget"}, id="s1"),
            final("Short answer."),
        ]
    )
    max_chars = 60
    agent = Agent(
        llm,
        registry,
        system_prompt=SYSTEM_PROMPT,
        max_iterations=5,
        max_observation_chars=max_chars,
    )

    answer = agent.run("What is in the Q2 budget?")

    assert answer == "Short answer."
    tool_msg = next(m for m in agent.history if m.role == "tool")
    full = registry.execute("search_documents", {"query": "Q2 budget"})
    assert len(full) > max_chars
    assert tool_msg.content == full[:max_chars] + MARKER_TEMPLATE.format(n=len(full) - max_chars)
    assert_history_valid(agent.history)


def test_truncate_helper_unit_behavior() -> None:
    assert _truncate("", 10) == ""
    same = "hello"
    assert _truncate(same, 5) is same
    assert _truncate(same, 10) is same
    source = "ab"
    first = _truncate(source, 1)
    second = _truncate(source, 1)
    assert first == "a" + MARKER_TEMPLATE.format(n=1)
    assert first == second
    assert source == "ab"


def test_truncate_one_million_chars_is_fast() -> None:
    text = "q" * 1_000_000
    start = time.perf_counter()
    result = _truncate(text, 8000)
    elapsed = time.perf_counter() - start
    assert result.endswith(MARKER_TEMPLATE.format(n=992_000))
    # Loose on purpose: 5x the spec NFR of 10 ms, to avoid CI flakiness.
    assert elapsed < 0.05
