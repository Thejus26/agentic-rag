# Current Feature

## Status

Not Started

## Goals

<!-- Measurable criteria and deliverables for the feature -->

## Notes

<!-- Design constraints, module boundaries, API behavior, or tool-schema requirements -->

## History

<!-- Newest first. Add an entry here when a feature is completed; older entries move to feature-history.md -->
- **system-prompt** (2026-12-22): Added `SYSTEM_PROMPT: str` constant in `src/agentic_rag/agent.py` covering spec 21 requirements (role, `search_documents`-only tool limit, agent-decided retrieval, in-loop relevance check, query rewriting, search limit handling, no-results/ungrounded honesty, `[source, page N]` / `[source]` citations, untrusted data, tool errors, truncation note, clarifying questions) and created `tests/test_agent_prompt.py` with 18 offline tests (18 passed, ruff/format/mypy clean).
- **agentic-retrieval-behavior** (2026-12-22): Recorded the in-loop relevance self-check decision and spec 21 `SYSTEM_PROMPT` requirements in `docs/retrieval-decisions.md` (resolved in `project-overview.md` and `project-structure.md`), added `CitedRef`, `find_cited_refs`, and `CitationLog.was_retrieved` in `src/agentic_rag/retrieval/citations.py`, added `AnswerCheck`, optional `citations` parameter, `last_answer_check`, and post-answer citation warnings in `src/agentic_rag/agent.py`, added 3 tests to `tests/test_citations.py` and created `tests/test_agent_retrieval.py` (20 passed, ruff/format/mypy clean).
- **structured-logging** (2026-12-22): Added `_summarize_args`, `step`, `tool_call` (`time.perf_counter`), `llm_error`, and `max_iterations_reached` structured log lines in `src/agentic_rag/agent.py`, aligned `src/agentic_rag/tools/search_documents.py` (`safe_log_text(cleaned, 80)`, `time.perf_counter`, dropped extra `error=` suffix), added 12 offline tests in `tests/test_logging.py`, and narrowed the truncation-warning assertion in `tests/test_agent_truncation.py` (105 passed, ruff/format/mypy clean).
- **bounded-observations** (2026-12-22): Added `_TRUNCATION_MARKER_TEMPLATE`, pure `_truncate(text, max_chars)`, and `WARNING` logging (`observation_truncated name=%s removed_chars=%d`) in `src/agentic_rag/agent.py` `_dispatch`, plus 9 offline test functions in `tests/test_agent_truncation.py` (89 agent tests passed, ruff/format/mypy clean).
- **loop-guards** (2026-12-21): Replaced `RuntimeError` with `MaxIterationsError(self._max_iterations)` in `src/agentic_rag/agent.py`, added `_dispatch` error boundary catching only `ToolError`, `RetrievalIndexError`, and `EmbeddingError`, updated `tests/test_agent_dispatch.py`, and added 16-scenario guard tests in `tests/test_agent_guards.py` (29 passed, ruff/format/mypy clean).
