"""Core bounded tool-calling agent loop."""

from __future__ import annotations

import logging
import time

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
_MAX_ARG_VALUE_LOG_CHARS = 60
_MAX_ARGS_SUMMARY_LOG_CHARS = 160


def _log_token(value: object, max_chars: int) -> str:
    """Sanitize a model-controlled name for a ``key=value`` log line.

    The result is single-quoted when it is empty or holds whitespace (ASCII or Unicode, such as
    a no-break space), a comma, a quote, ``=`` or a backslash, so it stays one token and cannot
    inject fake ``key=value`` fields. Inside the quotes, backslashes are escaped before quotes,
    so ``\\'`` always means a literal quote and a trailing backslash cannot close the quote early.
    """
    text = safe_log_text(value, max_chars)
    if text and not any(ch.isspace() or ch in ",'=\\" for ch in text):
        return text
    return "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _summarize_args(arguments: object) -> str:
    """Format tool arguments into a bounded, single-line log summary."""
    if not isinstance(arguments, dict):
        return "<invalid>"
    parts: list[str] = []
    for key, value in arguments.items():
        safe_key = _log_token(key, _MAX_ARG_VALUE_LOG_CHARS)
        if isinstance(value, str):
            parts.append(f"{safe_key}='{safe_log_text(value, _MAX_ARG_VALUE_LOG_CHARS)}'")
        else:
            parts.append(f"{safe_key}={type(value).__name__}")
    summary = " ".join(parts)
    if len(summary) > _MAX_ARGS_SUMMARY_LOG_CHARS:
        return summary[:_MAX_ARGS_SUMMARY_LOG_CHARS]
    return summary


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

        for step in range(1, self._max_iterations + 1):
            try:
                response = self._llm.send(
                    tuple(self._history),
                    self._registry.schemas(),
                    self._system_prompt,
                )
            except LLMError as exc:
                # Roll back first: a logging handler that raises must not leave a half-written
                # turn in the history.
                del self._history[start:]
                logger.error("llm_error type=%s", type(exc).__name__)
                raise

            requested = (
                ",".join(
                    _log_token(req.name, MAX_TOOL_NAME_LOG_CHARS) for req in response.tool_requests
                )
                or "none"
            )
            logger.info("step=%d requested_tools=%s", step, requested)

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

        logger.warning("max_iterations_reached iterations=%d", self._max_iterations)
        raise MaxIterationsError(self._max_iterations)

    def _dispatch(self, request: ToolRequest) -> ToolResult:
        """Execute one tool request and convert expected failures into observations."""
        safe_name = _log_token(request.name, MAX_TOOL_NAME_LOG_CHARS)
        args_summary = _summarize_args(request.arguments)
        start = time.perf_counter()
        try:
            content = self._registry.execute(request.name, request.arguments)
            is_error = False
            duration_ms = int((time.perf_counter() - start) * 1000)
            logger.info(
                "tool_call name=%s args=%s duration_ms=%d ok=true result_chars=%d",
                safe_name,
                args_summary,
                duration_ms,
                len(content),
            )
        except (ToolError, RetrievalIndexError, EmbeddingError) as exc:
            duration_ms = int((time.perf_counter() - start) * 1000)
            logger.warning(
                "tool_call name=%s args=%s duration_ms=%d ok=false error_type=%s",
                safe_name,
                args_summary,
                duration_ms,
                type(exc).__name__,
            )
            content, is_error = f"Error: {exc}", True
        removed = len(content) - self._max_observation_chars
        if removed > 0:
            logger.warning(
                "observation_truncated name=%s removed_chars=%d",
                safe_name,
                removed,
            )
        return ToolResult(
            tool_call_id=request.id,
            content=_truncate(content, self._max_observation_chars),
            is_error=is_error,
        )
