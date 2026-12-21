# Current Feature

## Status

Not Started

## Goals

<!-- Measurable criteria and deliverables for the active feature -->

## Notes

<!-- Design constraints, module boundaries, API behavior, or tool-schema requirements -->

## History

<!-- Newest first. Add an entry here when a feature is completed; older entries move to feature-history.md -->
- **indexer-and-ingest-script** (2026-12-21): Implemented `src/agentic_rag/ingest/indexer.py` (`IngestReport`, `ingest_corpus` with build-then-swap atomic replacement), `remove_index_dir` in `src/agentic_rag/store.py`, `scripts/ingest.py` CLI, and offline tests in `tests/test_indexer.py` and `tests/test_ingest_script.py`.
- **vector-store** (2026-12-21): Implemented `src/agentic_rag/store.py` (`IndexMetadata`, `ReadableStore`, `VectorStore`, `create_store`, `open_store` backed by `sqlite3` + `numpy`), `InMemoryVectorStore` in `tests/fakes.py`, `tests/test_store.py`, and documented format/limits in `docs/retrieval-decisions.md` and `README.md`.
- **embedding-client** (2026-12-21): Implemented `src/agentic_rag/embeddings.py` (`EmbeddingClient`, `FastEmbedClient`, `build_embedding_client`), `EMBEDDING_BATCH_SIZE` and `default_model_cache_dir()` in `src/agentic_rag/config.py`, and offline stub-model tests in `tests/test_embeddings.py`.
- **chunking** (2026-12-21): Implemented `src/agentic_rag/ingest/chunker.py` (`chunk_text`, `make_chunk_id`) for overlapping fixed-size character windowing with deterministic 32-char SHA-256 IDs and `tests/test_chunker.py`.
- **corpus-discovery-and-loaders** (2026-12-21): Implemented `src/agentic_rag/ingest/` (`discover.py` for containment-checked corpus discovery and `loaders.py` for text, Markdown, and PDF loading with `load_corpus`), `tests/helpers.py`, `tests/fixtures/encrypted.pdf`, `tests/test_discover.py`, and `tests/test_loaders.py`.
