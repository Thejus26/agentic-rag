"""Custom exception hierarchy for agentic_rag."""


class RagError(Exception):
    """Base exception for all agentic_rag errors."""


class ToolError(RagError):
    """Base exception for recoverable tool-dispatch errors."""


class UnknownToolError(ToolError):
    """Raised when the model requests a tool that is not registered."""


class InvalidArgumentsError(ToolError):
    """Raised when tool arguments fail schema or type validation."""


class ToolExecutionError(ToolError):
    """Raised when a tool fails during execution."""


class LLMError(RagError):
    """Base exception for language-model client failures."""


class APIError(LLMError):
    """Raised when the LLM provider returns an unexpected API error."""


class RateLimitError(LLMError):
    """Raised when the LLM provider rejects a request due to rate limits."""


class LLMTimeoutError(LLMError):
    """Raised when an LLM request times out."""


class EmbeddingError(RagError):
    """Raised when embedding generation fails."""


class IngestError(RagError):
    """Raised when document loading, chunking, or indexing fails."""


class RetrievalIndexError(RagError):
    """Raised when the retrieval index is missing, corrupt, or unreadable."""


class MaxIterationsError(RagError):
    """Raised when the agent loop exceeds the configured iteration limit."""

    iterations: int

    def __init__(self, iterations: int) -> None:
        self.iterations = iterations
        # args holds the int (not the message) so copy and pickle rebuild the exception correctly.
        super().__init__(iterations)

    def __str__(self) -> str:
        """Return the human-readable message."""
        return f"Agent exceeded maximum iterations ({self.iterations})."


class ConfigError(RagError):
    """Raised when configuration loading or validation fails."""
