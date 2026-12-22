# Current Feature

## Status

Not Started

## Goals

<!-- Add measurable criteria and deliverables when loading a feature -->

## Notes

<!-- Design constraints, module boundaries, API behavior, or tool-schema requirements -->

## History

<!-- Newest first. Add an entry here when a feature is completed; older entries move to feature-history.md -->
- **structured-logging** (2026-12-22): Added `_summarize_args`, `step`, `tool_call` (`time.perf_counter`), `llm_error`, and `max_iterations_reached` structured log lines in `src/agentic_rag/agent.py`, aligned `src/agentic_rag/tools/search_documents.py` (`safe_log_text(cleaned, 80)`, `time.perf_counter`, dropped extra `error=` suffix), added 12 offline tests in `tests/test_logging.py`, and narrowed the truncation-warning assertion in `tests/test_agent_truncation.py` (105 passed, ruff/format/mypy clean).
- **bounded-observations** (2026-12-22): Added `_TRUNCATION_MARKER_TEMPLATE`, pure `_truncate(text, max_chars)`, and `WARNING` logging (`observation_truncated name=%s removed_chars=%d`) in `src/agentic_rag/agent.py` `_dispatch`, plus 9 offline test functions in `tests/test_agent_truncation.py` (89 agent tests passed, ruff/format/mypy clean).
- **loop-guards** (2026-12-21): Replaced `RuntimeError` with `MaxIterationsError(self._max_iterations)` in `src/agentic_rag/agent.py`, added `_dispatch` error boundary catching only `ToolError`, `RetrievalIndexError`, and `EmbeddingError`, updated `tests/test_agent_dispatch.py`, and added 16-scenario guard tests in `tests/test_agent_guards.py` (29 passed, ruff/format/mypy clean).
- **agent-loop-core** (2026-12-21): Implemented `Agent` in `src/agentic_rag/agent.py` (constructor validation, immutable `history` tuple, `reset()`, empty/whitespace input check before `begin_question()`, bounded `for` loop calling `llm.send(...)`, sequential tool execution, `LLMError` history rollback) and added 23 offline tests in `tests/test_agent_core.py` and `tests/test_agent_dispatch.py`.
- **llm-client** (2026-12-21): Added `LLM_BASE_URL` (default `https://api.groq.com/openai/v1`) in `src/agentic_rag/config.py`, pinned `httpx==0.29.0`, documented Groq in `docs/llm-provider.md`, implemented `LLMClient` protocol and `OpenAICompatibleLLMClient` in `src/agentic_rag/llm.py` (bounded streaming reads, retries with `Retry-After`, safe error mapping, leak-free logging), and added 19 offline tests in `tests/test_llm_client.py`.
