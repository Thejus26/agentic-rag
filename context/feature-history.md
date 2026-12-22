# Feature History

Older completed feature entries archived from `context/current-feature.md`.

<!-- Newest first. Format: - `feature-name` (YYYY-MM-DD): what was added or changed, key files, and the spec it came from. -->

- **bounded-observations** (2026-12-22): Added `_TRUNCATION_MARKER_TEMPLATE`, pure `_truncate(text, max_chars)`, and `WARNING` logging (`observation_truncated name=%s removed_chars=%d`) in `src/agentic_rag/agent.py` `_dispatch`, plus 9 offline test functions in `tests/test_agent_truncation.py` (89 agent tests passed, ruff/format/mypy clean).
- **vector-store** (2026-12-21): Implemented `src/agentic_rag/store.py` (`IndexMetadata`, `ReadableStore`, `VectorStore`, `create_store`, `open_store` backed by `sqlite3` + `numpy`), `InMemoryVectorStore` in `tests/fakes.py`, `tests/test_store.py`, and documented format/limits in `docs/retrieval-decisions.md` and `README.md`.
