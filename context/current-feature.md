# Current Feature

## Status

Not Started

## Goals

<!-- Paste or write goals, or run /feature load <spec> -->

## Notes

<!-- Design constraints, module boundaries, API behavior, or tool-schema requirements -->

## History

<!-- Newest first. Add an entry here when a feature is completed; older entries move to feature-history.md -->
- **search-documents-tool** (2026-12-21): Implemented `src/agentic_rag/tools/search_documents.py` (`SearchBudget`, `SEARCH_LIMIT_MESSAGE_TEMPLATE`, `build_search_documents_tool`), added `MAX_QUERY_CHARS = 500` in `src/agentic_rag/config.py`, added `make_settings()` in `tests/helpers.py`, and added 20 offline tests in `tests/test_search_documents.py`.
- **retrieval-core** (2026-12-21): Implemented `src/agentic_rag/retrieval/` (`search.py`, `format.py`, `citations.py`), moved `clean_text` to `src/agentic_rag/text.py`, lowered `DEFAULT_MAX_CHUNK_CHARS` to `1000`, and added `build_index()` plus offline tests in `tests/test_search.py`, `tests/test_format.py`, and `tests/test_citations.py`.
- **tool-registry** (2026-12-21): Implemented `src/agentic_rag/tools/registry.py` (`ToolRegistry`, `ToolFunction`, `Draft202012Validator` argument validation, value-free error messages, `ToolError` normalization), pinned `jsonschema==4.26.0` and `types-jsonschema==4.26.0.20261220`, and added offline tests in `tests/test_registry.py`.
- **indexer-and-ingest-script** (2026-12-21): Implemented `src/agentic_rag/ingest/indexer.py` (`IngestReport`, `ingest_corpus` with build-then-swap atomic replacement), `remove_index_dir` in `src/agentic_rag/store.py`, `scripts/ingest.py` CLI, and offline tests in `tests/test_indexer.py` and `tests/test_ingest_script.py`.
- **vector-store** (2026-12-21): Implemented `src/agentic_rag/store.py` (`IndexMetadata`, `ReadableStore`, `VectorStore`, `create_store`, `open_store` backed by `sqlite3` + `numpy`), `InMemoryVectorStore` in `tests/fakes.py`, `tests/test_store.py`, and documented format/limits in `docs/retrieval-decisions.md` and `README.md`.
