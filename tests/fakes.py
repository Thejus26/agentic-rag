"""Test doubles and history assertions for agentic RAG tests."""

from __future__ import annotations

import hashlib
import itertools
import math
import re
from collections.abc import Sequence
from typing import Any

from agentic_rag.models import LLMResponse, Message, ToolRequest, ToolSchema

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class _CallIds:
    """Counter behind auto-generated tool-call ids (call_1, call_2, ...)."""

    def __init__(self) -> None:
        self._counter = itertools.count(1)

    def next_id(self) -> str:
        return f"call_{next(self._counter)}"

    def reset(self) -> None:
        self._counter = itertools.count(1)


_CALL_IDS = _CallIds()


def reset_call_ids() -> None:
    """Restart auto-generated tool-call ids at call_1 (an autouse fixture calls this per test)."""
    _CALL_IDS.reset()


class FakeLLM:
    """Deterministic scripted LLM client for offline tests."""

    def __init__(self, script: Sequence[LLMResponse | Exception]) -> None:
        self._script = list(script)
        self._cursor = 0
        self.calls: list[tuple[tuple[Message, ...], tuple[ToolSchema, ...], str]] = []

    def send(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSchema],
        system: str,
    ) -> LLMResponse:
        """Record the call snapshot and return the next scripted response or raise."""
        self.calls.append((tuple(messages), tuple(tools), system))
        if self._cursor >= len(self._script):
            raise AssertionError("FakeLLM script exhausted")
        item = self._script[self._cursor]
        self._cursor += 1
        if isinstance(item, Exception):
            raise item
        return item


def final(text: str) -> LLMResponse:
    """Build a final (no tool requests) LLMResponse."""
    return LLMResponse(text=text)


def tool_call(
    name: str,
    arguments: dict[str, Any] | str,
    id: str | None = None,
) -> LLMResponse:
    """Build an LLMResponse containing a single tool request."""
    req_id = id if id is not None else _CALL_IDS.next_id()
    return LLMResponse(
        text="",
        tool_requests=(ToolRequest(id=req_id, name=name, arguments=arguments),),
    )


def tool_calls(*requests: ToolRequest, text: str = "") -> LLMResponse:
    """Build an LLMResponse containing multiple tool requests."""
    return LLMResponse(text=text, tool_requests=tuple(requests))


class FakeEmbedder:
    """Deterministic bag-of-words hash embedder producing unit-length vectors.

    Words are lowercase ASCII letters and digits only (``[a-z0-9]+``); other characters split
    words, so text with no ASCII letters or digits gives a zero vector.
    """

    model_name: str = "fake-embedder"

    def __init__(self, dimension: int = 64) -> None:
        if dimension < 1:
            raise ValueError("dimension must be 1 or more")
        self.dimension = dimension
        self.calls: list[tuple[str, ...]] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed texts into deterministic unit vectors (zero vector if no tokens)."""
        self.calls.append(tuple(texts))
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:8], "big") % self.dimension
            vec[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec]


def assert_history_valid(messages: Sequence[Message]) -> None:
    """Assert that a conversation history follows valid tool-call/result ordering."""
    if not messages:
        return
    if messages[0].role == "tool":
        raise AssertionError(
            f"Tool message cannot appear first in history (id={messages[0].tool_call_id!r})"
        )

    pending_ids: list[str] = []
    seen_request_ids: set[str] = set()
    answered_ids: set[str] = set()

    for msg in messages:
        if msg.role in ("user", "assistant"):
            if pending_ids:
                raise AssertionError(
                    f"Unanswered tool request(s) before {msg.role} message: {pending_ids[0]!r}"
                )
            if msg.role == "assistant" and msg.tool_requests:
                for req in msg.tool_requests:
                    if req.id in seen_request_ids:
                        raise AssertionError(f"Duplicate tool request id: {req.id!r}")
                    seen_request_ids.add(req.id)
                    pending_ids.append(req.id)
        elif msg.role == "tool":
            call_id = msg.tool_call_id
            if call_id is None or call_id not in seen_request_ids:
                raise AssertionError(f"Tool result for unknown request id: {call_id!r}")
            if call_id in answered_ids:
                raise AssertionError(f"Tool request id answered twice: {call_id!r}")
            if not pending_ids or pending_ids[0] != call_id:
                expected = pending_ids[0] if pending_ids else None
                raise AssertionError(
                    f"Tool result out of order: got {call_id!r}, expected {expected!r}"
                )
            pending_ids.pop(0)
            answered_ids.add(call_id)

    if pending_ids:
        raise AssertionError(f"Unanswered tool request(s) at end of history: {pending_ids[0]!r}")
