# Current Feature

## Status

Not Started

## Goals

<!-- Measurable criteria and deliverables for the active feature -->

## Notes

<!-- Design constraints, module boundaries, API behavior, or tool-schema requirements -->

## History

<!-- Newest first. Add an entry here when a feature is completed; older entries move to feature-history.md -->
- **offline-end-to-end-tests** (2026-12-22): Added `RunResult` and `run_scripted(...)` in `tests/helpers.py` and created `tests/test_agent_e2e.py` with 11 offline end-to-end tests covering all 6 spec 23 flows (no search, one search cited, rewrite, honest not found / limit / never stops, oversized chunk truncation, injection inert / obeying model) plus `test_default_limits_are_used` (11 passed in 2.35s, ruff/format/mypy clean).
- **cli** (2026-12-22): Added `src/agentic_rag/cli.py` (single-question and interactive modes, `-v`/`-vv` logging, `quiet_http_client_loggers()`, safe streams with `errors="replace"`, exit codes 0/1/2/3/4/5/6/130, fixed error wording with ingest hint), `src/agentic_rag/__main__.py`, updated `context/code-build.md` section 3 with exit codes 5 and 6, and created `tests/test_cli.py` with 25 offline tests (25 passed, ruff/format/mypy clean).
- **system-prompt** (2026-12-22): Added `SYSTEM_PROMPT: str` constant in `src/agentic_rag/agent.py` covering spec 21 requirements (role, `search_documents`-only tool limit, agent-decided retrieval, in-loop relevance check, query rewriting, search limit handling, no-results/ungrounded honesty, `[source, page N]` / `[source]` citations, untrusted data, tool errors, truncation note, clarifying questions) and created `tests/test_agent_prompt.py` with 18 offline tests (18 passed, ruff/format/mypy clean).
- **agentic-retrieval-behavior** (2026-12-22): Recorded the in-loop relevance self-check decision and spec 21 `SYSTEM_PROMPT` requirements in `docs/retrieval-decisions.md` (resolved in `project-overview.md` and `project-structure.md`), added `CitedRef`, `find_cited_refs`, and `CitationLog.was_retrieved` in `src/agentic_rag/retrieval/citations.py`, added `AnswerCheck`, optional `citations` parameter, `last_answer_check`, and post-answer citation warnings in `src/agentic_rag/agent.py`, added 3 tests to `tests/test_citations.py` and created `tests/test_agent_retrieval.py` (20 passed, ruff/format/mypy clean).
- **structured-logging** (2026-12-22): Added `_summarize_args`, `step`, `tool_call` (`time.perf_counter`), `llm_error`, and `max_iterations_reached` structured log lines in `src/agentic_rag/agent.py`, aligned `src/agentic_rag/tools/search_documents.py` (`safe_log_text(cleaned, 80)`, `time.perf_counter`, dropped extra `error=` suffix), added 12 offline tests in `tests/test_logging.py`, and narrowed the truncation-warning assertion in `tests/test_agent_truncation.py` (105 passed, ruff/format/mypy clean).
