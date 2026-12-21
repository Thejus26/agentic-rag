"""Core Agent lifecycle, validation, history immutability, and error rollback tests."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from agentic_rag.agent import Agent
from agentic_rag.errors import APIError, LLMError
from agentic_rag.models import ToolSchema
from agentic_rag.tools.registry import ToolRegistry
from tests.fakes import FakeLLM, assert_history_valid, final, tool_call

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


def _make_echo_registry() -> tuple[ToolRegistry, list[int]]:
    calls = [0]

    def echo(args: dict[str, Any]) -> str:
        return f"echo:{args['text']}"

    def on_reset() -> None:
        calls[0] += 1

    registry = ToolRegistry()
    registry.register(_echo_schema(), echo, reset=on_reset)
    return registry, calls


def _make_agent(
    llm: FakeLLM,
    registry: ToolRegistry,
    *,
    system_prompt: str = SYSTEM_PROMPT,
    max_iterations: int = 10,
    max_observation_chars: int = 8000,
) -> Agent:
    return Agent(
        llm,
        registry,
        system_prompt=system_prompt,
        max_iterations=max_iterations,
        max_observation_chars=max_observation_chars,
    )


@pytest.mark.parametrize(
    ("max_iterations", "max_observation_chars", "system_prompt", "message"),
    [
        (0, 8000, SYSTEM_PROMPT, "max_iterations"),
        (-1, 8000, SYSTEM_PROMPT, "max_iterations"),
        (10, 0, SYSTEM_PROMPT, "max_observation_chars"),
        (10, -5, SYSTEM_PROMPT, "max_observation_chars"),
        (10, 8000, "", "system_prompt"),
    ],
)
def test_constructor_validation(
    max_iterations: int,
    max_observation_chars: int,
    system_prompt: str,
    message: str,
) -> None:
    registry, _ = _make_echo_registry()
    with pytest.raises(ValueError, match=message):
        Agent(
            FakeLLM([]),
            registry,
            system_prompt=system_prompt,
            max_iterations=max_iterations,
            max_observation_chars=max_observation_chars,
        )


def test_constructor_accepts_minimum_limits() -> None:
    registry, _ = _make_echo_registry()
    agent = _make_agent(FakeLLM([final("ok")]), registry, max_iterations=1, max_observation_chars=1)

    assert agent.run("hi") == "ok"
    assert_history_valid(agent.history)


def test_direct_answer_no_tool() -> None:
    registry, reset_calls = _make_echo_registry()
    llm = FakeLLM([final("hello world")])
    agent = _make_agent(llm, registry)

    result = agent.run("hi")

    assert result == "hello world"
    assert len(llm.calls) == 1
    assert reset_calls[0] == 1
    assert len(agent.history) == 2
    assert agent.history[0].role == "user"
    assert agent.history[0].content == "hi"
    assert agent.history[1].role == "assistant"
    assert agent.history[1].content == "hello world"
    assert_history_valid(agent.history)


def test_history_is_immutable_tuple() -> None:
    registry, _ = _make_echo_registry()
    agent = _make_agent(FakeLLM([final("ok")]), registry)
    agent.run("hi")

    snapshot = agent.history
    assert isinstance(snapshot, tuple)
    with pytest.raises(AttributeError):
        snapshot.append("x")  # type: ignore[attr-defined]

    copy = list(snapshot)
    copy.clear()
    assert len(agent.history) == 2
    assert_history_valid(agent.history)


def test_reset_and_multi_turn_history() -> None:
    registry, reset_calls = _make_echo_registry()
    llm = FakeLLM([final("first"), final("second")])
    agent = _make_agent(llm, registry)

    assert agent.run("q1") == "first"
    assert agent.run("q2") == "second"
    assert len(agent.history) == 4
    assert reset_calls[0] == 2
    assert_history_valid(agent.history)

    agent.reset()
    assert agent.history == ()


def test_run_after_reset_starts_a_fresh_conversation() -> None:
    registry, reset_calls = _make_echo_registry()
    llm = FakeLLM([final("first"), final("second")])
    agent = _make_agent(llm, registry)

    agent.run("q1")
    agent.reset()

    assert agent.run("q2") == "second"
    assert [m.content for m in agent.history] == ["q2", "second"]
    assert [m.content for m in llm.calls[1][0]] == ["q2"]
    assert reset_calls[0] == 2
    assert_history_valid(agent.history)


@pytest.mark.parametrize("bad_input", ["", "   ", "\t\n"])
def test_empty_or_whitespace_input_rejected(bad_input: str) -> None:
    registry, reset_calls = _make_echo_registry()
    llm = FakeLLM([])
    agent = _make_agent(llm, registry)

    with pytest.raises(ValueError):
        agent.run(bad_input)

    assert reset_calls[0] == 0
    assert llm.calls == []
    assert agent.history == ()


@pytest.mark.parametrize(
    "exc",
    [LLMError("boom"), APIError("bad gateway")],
)
def test_llm_error_on_first_call_rolls_back_history(exc: LLMError) -> None:
    registry, reset_calls = _make_echo_registry()
    llm = FakeLLM([exc])
    agent = _make_agent(llm, registry)

    with pytest.raises(type(exc)) as excinfo:
        agent.run("question")

    assert excinfo.value is exc  # re-raised as is, not wrapped
    assert agent.history == ()
    assert reset_calls[0] == 1


def test_llm_error_on_later_call_rolls_back_history() -> None:
    registry, _ = _make_echo_registry()
    error = APIError("timeout")
    llm = FakeLLM(
        [
            tool_call("echo", {"text": "a"}, id="call_1"),
            error,
            final("recovered"),
        ]
    )
    agent = _make_agent(llm, registry)

    with pytest.raises(APIError) as excinfo:
        agent.run("question")

    assert excinfo.value is error
    assert agent.history == ()

    # The same agent retries cleanly: no leftover user, assistant or tool messages.
    assert agent.run("question") == "recovered"
    assert [m.role for m in agent.history] == ["user", "assistant"]
    assert [m.content for m in llm.calls[2][0]] == ["question"]
    assert_history_valid(agent.history)


def test_llm_error_keeps_earlier_conversation_turns() -> None:
    registry, _ = _make_echo_registry()
    error = APIError("x")
    llm = FakeLLM([final("a"), error, final("b")])
    agent = _make_agent(llm, registry)

    assert agent.run("q1") == "a"
    before = agent.history

    with pytest.raises(APIError) as excinfo:
        agent.run("q2")

    assert excinfo.value is error
    assert agent.history == before
    assert agent.run("q2") == "b"
    assert [m.content for m in agent.history] == ["q1", "a", "q2", "b"]
    assert_history_valid(agent.history)


def test_llm_error_after_tool_turn_keeps_earlier_conversation_turns() -> None:
    registry, _ = _make_echo_registry()
    error = APIError("x")
    llm = FakeLLM(
        [
            final("a"),
            tool_call("echo", {"text": "x"}, id="call_1"),
            error,
            final("b"),
        ]
    )
    agent = _make_agent(llm, registry)

    agent.run("q1")
    before = agent.history

    with pytest.raises(APIError) as excinfo:
        agent.run("q2")

    assert excinfo.value is error
    assert agent.history == before
    assert_history_valid(agent.history)
    assert agent.run("q2") == "b"
    assert_history_valid(agent.history)


def test_begin_question_called_once_per_run_with_multiple_iterations() -> None:
    registry, reset_calls = _make_echo_registry()
    llm = FakeLLM(
        [
            tool_call("echo", {"text": "1"}),
            tool_call("echo", {"text": "2"}),
            final("done"),
        ]
    )
    agent = _make_agent(llm, registry)

    assert agent.run("multi") == "done"
    assert reset_calls[0] == 1
    assert_history_valid(agent.history)


def test_begin_question_runs_before_the_first_llm_call() -> None:
    llm = FakeLLM([final("ok")])
    sent_when_reset: list[int] = []
    registry = ToolRegistry()
    registry.register(
        _echo_schema(),
        lambda args: str(args["text"]),
        reset=lambda: sent_when_reset.append(len(llm.calls)),
    )
    agent = _make_agent(llm, registry)

    agent.run("hi")

    assert sent_when_reset == [0]


FORBIDDEN_AGENT_IMPORTS = (
    "agentic_rag.cli",
    "agentic_rag.ingest",
    "agentic_rag.embeddings",
    "agentic_rag.store",
    "agentic_rag.tools.search_documents",
)
ALLOWED_TOOLS_MODULE = "agentic_rag.tools.registry"


def _imported_modules(source: str, package: str = "agentic_rag") -> set[str]:
    """Return every dotted name a module imports, with relative imports resolved."""
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                # agent.py lives directly in `package`, so one dot means `package` itself.
                parts = package.split(".")
                base = ".".join(parts[: len(parts) - (node.level - 1)])
                module = f"{base}.{node.module}" if node.module else base
            else:
                module = node.module or ""
            imported.add(module)
            imported.update(f"{module}.{alias.name}" for alias in node.names)
    return imported


def _is_forbidden(name: str) -> bool:
    if any(name == bad or name.startswith(bad + ".") for bad in FORBIDDEN_AGENT_IMPORTS):
        return True
    # Spec 16: no individual tool module. Only the registry module may be imported.
    if name.startswith("agentic_rag.tools."):
        return name != ALLOWED_TOOLS_MODULE and not name.startswith(ALLOWED_TOOLS_MODULE + ".")
    return False


def _forbidden_hits(imported: set[str]) -> list[str]:
    return sorted(name for name in imported if _is_forbidden(name))


@pytest.mark.parametrize(
    "line",
    [
        "from agentic_rag import cli",
        "from . import cli",
        "from .cli import main",
        "import agentic_rag.cli as c",
        "import agentic_rag.store.sqlite",
        "from agentic_rag.ingest.chunker import chunk_text",
        "from agentic_rag.tools import search_documents",
        "from agentic_rag.tools.some_future_tool import run",
    ],
)
def test_import_boundary_check_catches_evasive_imports(line: str) -> None:
    assert _forbidden_hits(_imported_modules(line))


def test_import_boundary_check_allows_registry_and_protocol_imports() -> None:
    source = (
        "from agentic_rag.tools.registry import ToolRegistry\n"
        "from agentic_rag.llm import LLMClient\n"
        "from agentic_rag.models import Message\n"
    )

    assert _forbidden_hits(_imported_modules(source)) == []


def test_agent_import_boundary() -> None:
    agent_path = Path(__file__).resolve().parents[1] / "src" / "agentic_rag" / "agent.py"
    imported = _imported_modules(agent_path.read_text(encoding="utf-8"))

    assert _forbidden_hits(imported) == []
