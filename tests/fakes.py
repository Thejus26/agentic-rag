"""Test doubles and history assertions for agentic RAG tests."""

from __future__ import annotations

import hashlib
import itertools
import math
import re
from collections.abc import Sequence
from typing import Any

from agentic_rag.errors import IngestError, RetrievalIndexError
from agentic_rag.models import Chunk, LLMResponse, Message, SearchHit, ToolRequest, ToolSchema
from agentic_rag.store import IndexMetadata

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

    @property
    def remaining(self) -> int:
        """Number of scripted replies not yet used."""
        return len(self._script) - self._cursor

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


class InMemoryVectorStore:
    """In-memory VectorStore test double (no disk I/O; save() is a no-op)."""

    def __init__(self, metadata: IndexMetadata) -> None:
        self._metadata = metadata
        self._chunks: list[Chunk] = []
        self._vectors: list[list[float]] = []
        self._seen_ids: set[str] = set()

    @property
    def metadata(self) -> IndexMetadata:
        return self._metadata

    def count(self) -> int:
        return len(self._chunks)

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        batch_ids: set[str] = set()
        validated: list[list[float]] = []
        dim = self._metadata.dimension
        for chunk, vec in zip(chunks, vectors, strict=True):
            if chunk.id in self._seen_ids or chunk.id in batch_ids:
                raise IngestError("duplicate chunk id")
            batch_ids.add(chunk.id)
            if len(vec) != dim:
                raise ValueError("vector length does not match index dimension")
            vec_list = [float(x) for x in vec]
            if not all(math.isfinite(x) for x in vec_list):
                raise ValueError("vector contains non-finite values")
            validated.append(vec_list)
        self._chunks.extend(chunks)
        self._vectors.extend(validated)
        self._seen_ids.update(batch_ids)

    def query(self, vector: Sequence[float], top_k: int) -> list[SearchHit]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if len(vector) != self._metadata.dimension:
            raise RetrievalIndexError("vector size does not match the index")
        q = [float(x) for x in vector]
        if not all(math.isfinite(x) for x in q):
            raise ValueError("query vector contains non-finite values")
        if not self._chunks:
            return []
        q_norm = math.sqrt(sum(x * x for x in q))
        scored: list[tuple[float, str, Chunk]] = []
        for chunk, vec in zip(self._chunks, self._vectors, strict=True):
            if q_norm == 0.0:
                score = 0.0
            else:
                v_norm = math.sqrt(sum(x * x for x in vec))
                if v_norm == 0.0:
                    score = 0.0
                else:
                    dot = sum(a * b for a, b in zip(q, vec, strict=True))
                    score = max(-1.0, min(1.0, dot / (q_norm * v_norm)))
            scored.append((round(score, 12) + 0.0, chunk.id, chunk))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [SearchHit(chunk=c, score=s) for s, _, c in scored[:top_k]]

    def save(self) -> None:
        return None
