# Current Feature

## Status

Not Started

## Goals

<!-- Define goals and deliverables when loading a feature -->

## Notes

<!-- Design constraints, module boundaries, API behavior, or tool-schema requirements -->

## History

<!-- Newest first. Add an entry here when a feature is completed; older entries move to feature-history.md -->
- **loop-guards** (2026-12-21): Replaced `RuntimeError` with `MaxIterationsError(self._max_iterations)` in `src/agentic_rag/agent.py`, added `_dispatch` error boundary catching only `ToolError`, `RetrievalIndexError`, and `EmbeddingError`, updated `tests/test_agent_dispatch.py`, and added 16-scenario guard tests in `tests/test_agent_guards.py` (29 passed, ruff/format/mypy clean).
- **agent-loop-core** (2026-12-21): Implemented `Agent` in `src/agentic_rag/agent.py` (constructor validation, immutable `history` tuple, `reset()`, empty/whitespace input check before `begin_question()`, bounded `for` loop calling `llm.send(...)`, sequential tool execution, `LLMError` history rollback) and added 23 offline tests in `tests/test_agent_core.py` and `tests/test_agent_dispatch.py`.
- **llm-client** (2026-12-21): Added `LLM_BASE_URL` (default `https://api.groq.com/openai/v1`) in `src/agentic_rag/config.py`, pinned `httpx==0.29.0`, documented Groq in `docs/llm-provider.md`, implemented `LLMClient` protocol and `OpenAICompatibleLLMClient` in `src/agentic_rag/llm.py` (bounded streaming reads, retries with `Retry-After`, safe error mapping, leak-free logging), and added 19 offline tests in `tests/test_llm_client.py`.
- **default-registry** (2026-12-21): Implemented `src/agentic_rag/tools/__init__.py` (`build_default_registry`), updated `context/project-structure.md`, and added wiring and least-privilege tests in `tests/test_default_registry.py`.
- **search-documents-tool** (2026-12-21): Implemented `src/agentic_rag/tools/search_documents.py` (`SearchBudget`, `SEARCH_LIMIT_MESSAGE_TEMPLATE`, `build_search_documents_tool`), added `MAX_QUERY_CHARS = 500` in `src/agentic_rag/config.py`, added `make_settings()` in `tests/helpers.py`, and added 20 offline tests in `tests/test_search_documents.py`.
