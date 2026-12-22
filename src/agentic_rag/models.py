"""Shared immutable data models for agentic RAG."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any, Literal, get_args

Role = Literal["user", "assistant", "tool"]


def _validate_relative_source(source: str) -> None:
    """Validate that *source* is a non-empty relative path without '..' segments."""
    if not source.strip():
        raise ValueError("source must not be empty")
    posix = PurePosixPath(source)
    win = PureWindowsPath(source)
    # win.root catches "\foo" (rooted, no drive): absolute on the current drive of a Windows host.
    if posix.is_absolute() or win.is_absolute() or win.drive != "" or win.root != "":
        raise ValueError(f"source must be a relative path: {source!r}")
    if ".." in posix.parts or ".." in win.parts:
        raise ValueError(f"source must not contain '..': {source!r}")
    # "." normalises to no parts: it names the corpus root itself, not a file.
    if not posix.parts or not win.parts:
        raise ValueError(f"source must name a file inside the corpus: {source!r}")


@dataclass(frozen=True)
class ToolRequest:
    """A tool invocation requested by the LLM."""

    id: str
    name: str
    arguments: dict[str, Any] | str
    # Opaque token some providers (Gemini 3+) attach to a call and require back unchanged.
    thought_signature: str | None = None

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("id must not be empty")


@dataclass(frozen=True)
class ToolResult:
    """The result of executing a tool request."""

    tool_call_id: str
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class ToolSchema:
    """JSON-schema description of a tool exposed to the LLM."""

    name: str
    description: str
    parameters: dict[str, Any]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("name must not be empty")


@dataclass(frozen=True)
class Message:
    """A single message in the conversation history."""

    role: Role
    content: str
    tool_requests: tuple[ToolRequest, ...] = ()
    tool_call_id: str | None = None

    def __post_init__(self) -> None:
        # Role is only a Literal for the type checker; the request builder trusts it at runtime.
        if self.role not in get_args(Role):
            raise ValueError("role must be one of: user, assistant, tool")
        # A tool result is matched to its request by id; without one no provider accepts it.
        if self.role == "tool" and not (self.tool_call_id and self.tool_call_id.strip()):
            raise ValueError("a tool message needs a tool_call_id")
        if self.role != "tool" and self.tool_call_id is not None:
            raise ValueError("only a tool message can carry a tool_call_id")
        # The request builder only serializes tool requests on assistant turns; elsewhere they
        # would be dropped without a word.
        if self.tool_requests and self.role != "assistant":
            raise ValueError("only an assistant message can carry tool_requests")

    @classmethod
    def user(cls, text: str) -> Message:
        """Create a user message; raises ValueError if text is empty."""
        if not text:
            raise ValueError("content must not be empty")
        return cls(role="user", content=text)

    @classmethod
    def assistant(
        cls,
        text: str,
        tool_requests: tuple[ToolRequest, ...] = (),
    ) -> Message:
        """Create an assistant message; empty text is allowed only with tool_requests."""
        if not text and not tool_requests:
            raise ValueError("content must not be empty")
        return cls(role="assistant", content=text, tool_requests=tool_requests)

    @classmethod
    def tool(cls, result: ToolResult) -> Message:
        """Create a tool-result message from a ToolResult."""
        return cls(role="tool", content=result.content, tool_call_id=result.tool_call_id)


@dataclass(frozen=True)
class LLMResponse:
    """Response returned by an LLM client."""

    text: str
    tool_requests: tuple[ToolRequest, ...] = ()

    @property
    def is_final(self) -> bool:
        """Return True iff the response contains no tool requests."""
        return len(self.tool_requests) == 0


@dataclass(frozen=True)
class Chunk:
    """An indexed text chunk from a corpus document."""

    id: str
    source: str
    page: int | None
    index: int
    text: str

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("id must not be empty")
        if not self.text:
            raise ValueError("text must not be empty")
        if self.index < 0:
            raise ValueError("index must be >= 0")
        if self.page is not None and self.page < 1:
            raise ValueError("page must be >= 1 or None")
        _validate_relative_source(self.source)


@dataclass(frozen=True)
class SearchHit:
    """A retrieved chunk paired with its similarity score (higher = more similar)."""

    chunk: Chunk
    score: float


@dataclass(frozen=True)
class Citation:
    """A source citation referencing a retrieved chunk."""

    source: str
    page: int | None
    chunk_id: str

    def __post_init__(self) -> None:
        _validate_relative_source(self.source)
