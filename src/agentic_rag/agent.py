"""Core bounded tool-calling agent loop."""

from __future__ import annotations

import logging

from agentic_rag.errors import (
    EmbeddingError,
    LLMError,
    MaxIterationsError,
    RetrievalIndexError,
    ToolError,
)
from agentic_rag.llm import LLMClient
from agentic_rag.logtext import safe_log_text
from agentic_rag.models import Message, ToolRequest, ToolResult
from agentic_rag.tools.registry import MAX_TOOL_NAME_LOG_CHARS, ToolRegistry

logger = logging.getLogger(__name__)

_TRUNCATION_MARKER_TEMPLATE = "\n... [truncated, {n} more characters]"


def _truncate(text: str, max_chars: int) -> str:
    """Truncate text to at most max_chars code points, appending a marker if cut."""
    if len(text) <= max_chars:
        return text
    removed = len(text) - max_chars
    return text[:max_chars] + _TRUNCATION_MARKER_TEMPLATE.format(n=removed)


class Agent:
    """Bounded tool-calling agent that delegates retrieval decisions to the model."""

    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        *,
        system_prompt: str,
        max_iterations: int,
        max_observation_chars: int,
    ) -> None:
        if not system_prompt:
            raise ValueError("system_prompt must not be empty")
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        if max_observation_chars < 1:
            raise ValueError("max_observation_chars must be >= 1")

        self._llm = llm
        self._registry = registry
        self._system_prompt = system_prompt
        self._max_iterations = max_iterations
        self._max_observation_chars = max_observation_chars
        self._history: list[Message] = []

    @property
    def history(self) -> tuple[Message, ...]:
        """Return an immutable snapshot of the conversation history."""
        return tuple(self._history)

    def reset(self) -> None:
        """Clear the conversation history."""
        self._history.clear()

    def run(self, user_input: str) -> str:
        """Run the bounded tool-calling loop for one user message."""
        if not user_input.strip():
            raise ValueError("user_input must not be empty or whitespace")

        start = len(self._history)
        self._registry.begin_question()
        self._history.append(Message.user(user_input))

        for _ in range(self._max_iterations):
            try:
                response = self._llm.send(
                    tuple(self._history),
                    self._registry.schemas(),
                    self._system_prompt,
                )
            except LLMError:
                del self._history[start:]
                raise

            if not response.tool_requests:
                self._history.append(Message.assistant(response.text))
                return response.text

            # Dispatch first, then append the assistant turn and all results together. If a
            # request raises something that must propagate (KeyboardInterrupt, a registry bug),
            # the history never holds an assistant turn with missing tool results, so a caller
            # that catches the exception and reuses this Agent still sends a valid transcript.
            results = [self._dispatch(request) for request in response.tool_requests]
            self._history.append(Message.assistant(response.text, response.tool_requests))
            self._history.extend(Message.tool(result) for result in results)

        raise MaxIterationsError(self._max_iterations)

    def _dispatch(self, request: ToolRequest) -> ToolResult:
        """Execute one tool request and convert expected failures into observations."""
        try:
            content = self._registry.execute(request.name, request.arguments)
            is_error = False
        except (ToolError, RetrievalIndexError, EmbeddingError) as exc:
            content, is_error = f"Error: {exc}", True
        removed = len(content) - self._max_observation_chars
        if removed > 0:
            logger.warning(
                "observation_truncated name=%s removed_chars=%d",
                safe_log_text(request.name, MAX_TOOL_NAME_LOG_CHARS),
                removed,
            )
        return ToolResult(
            tool_call_id=request.id,
            content=_truncate(content, self._max_observation_chars),
            is_error=is_error,
        )
