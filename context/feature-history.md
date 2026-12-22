# Feature History

Older completed feature entries archived from `context/current-feature.md`.

<!-- Newest first. Format: - `feature-name` (YYYY-MM-DD): what was added or changed, key files, and the spec it came from. -->

- **structured-logging** (2026-12-22): Added `_summarize_args`, `step`, `tool_call` (`time.perf_counter`), `llm_error`, and `max_iterations_reached` structured log lines in `src/agentic_rag/agent.py`, aligned `src/agentic_rag/tools/search_documents.py` (`safe_log_text(cleaned, 80)`, `time.perf_counter`, dropped extra `error=` suffix), added 12 offline tests in `tests/test_logging.py`, and narrowed the truncation-warning assertion in `tests/test_agent_truncation.py` (105 passed, ruff/format/mypy clean).
- **bounded-observations** (2026-12-22): Added `_TRUNCATION_MARKER_TEMPLATE`, pure `_truncate(text, max_chars)`, and `WARNING` logging (`observation_truncated name=%s removed_chars=%d`) in `src/agentic_rag/agent.py` `_dispatch`, plus 9 offline test functions in `tests/test_agent_truncation.py` (89 agent tests passed, ruff/format/mypy clean).
- **vector-store** (2026-12-21): Implemented `src/agentic_rag/store.py` (`IndexMetadata`, `ReadableStore`, `VectorStore`, `create_store`, `open_store` backed by `sqlite3` + `numpy`), `InMemoryVectorStore` in `tests/fakes.py`, `tests/test_store.py`, and documented format/limits in `docs/retrieval-decisions.md` and `README.md`.
