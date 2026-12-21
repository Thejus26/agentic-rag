"""Core bounded tool-calling agent loop."""

from __future__ import annotations

from agentic_rag.errors import LLMError
from agentic_rag.llm import LLMClient
from agentic_rag.models import Message, ToolResult
from agentic_rag.tools.registry import ToolRegistry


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

            self._history.append(Message.assistant(response.text, response.tool_requests))
            for request in response.tool_requests:
                content = self._registry.execute(request.name, request.arguments)
                self._history.append(
                    Message.tool(ToolResult(tool_call_id=request.id, content=content))
                )

        raise RuntimeError(
            f"Agent did not produce a final answer within {self._max_iterations} iterations"
        )
