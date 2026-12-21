# Current Feature

## Status

Not Started

## Goals

<!-- Measurable criteria and deliverables for the feature -->

## Notes

<!-- Design constraints, module boundaries, API behavior, or tool-schema requirements -->

## History

<!-- Newest first. Add an entry here when a feature is completed; older entries move to feature-history.md -->
- **retrieval-core** (2026-12-21): Implemented `src/agentic_rag/retrieval/` (`search.py`, `format.py`, `citations.py`), moved `clean_text` to `src/agentic_rag/text.py`, lowered `DEFAULT_MAX_CHUNK_CHARS` to `1000`, and added `build_index()` plus offline tests in `tests/test_search.py`, `tests/test_format.py`, and `tests/test_citations.py`.
- **tool-registry** (2026-12-21): Implemented `src/agentic_rag/tools/registry.py` (`ToolRegistry`, `ToolFunction`, `Draft202012Validator` argument validation, value-free error messages, `ToolError` normalization), pinned `jsonschema==4.26.0` and `types-jsonschema==4.26.0.20261220`, and added offline tests in `tests/test_registry.py`.
- **indexer-and-ingest-script** (2026-12-21): Implemented `src/agentic_rag/ingest/indexer.py` (`IngestReport`, `ingest_corpus` with build-then-swap atomic replacement), `remove_index_dir` in `src/agentic_rag/store.py`, `scripts/ingest.py` CLI, and offline tests in `tests/test_indexer.py` and `tests/test_ingest_script.py`.
- **vector-store** (2026-12-21): Implemented `src/agentic_rag/store.py` (`IndexMetadata`, `ReadableStore`, `VectorStore`, `create_store`, `open_store` backed by `sqlite3` + `numpy`), `InMemoryVectorStore` in `tests/fakes.py`, `tests/test_store.py`, and documented format/limits in `docs/retrieval-decisions.md` and `README.md`.
- **embedding-client** (2026-12-21): Implemented `src/agentic_rag/embeddings.py` (`EmbeddingClient`, `FastEmbedClient`, `build_embedding_client`), `EMBEDDING_BATCH_SIZE` and `default_model_cache_dir()` in `src/agentic_rag/config.py`, and offline stub-model tests in `tests/test_embeddings.py`.
