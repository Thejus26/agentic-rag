# Current Feature

## Status

Not Started

## Goals

<!-- Measurable criteria and deliverables for the feature -->

## Notes

<!-- Design constraints, module boundaries, API behavior, or tool-schema requirements -->

## History

<!-- Newest first. Add an entry here when a feature is completed; older entries move to feature-history.md -->
- **embedding-client** (2026-12-21): Implemented `src/agentic_rag/embeddings.py` (`EmbeddingClient`, `FastEmbedClient`, `build_embedding_client`), `EMBEDDING_BATCH_SIZE` and `default_model_cache_dir()` in `src/agentic_rag/config.py`, and offline stub-model tests in `tests/test_embeddings.py`.
- **chunking** (2026-12-21): Implemented `src/agentic_rag/ingest/chunker.py` (`chunk_text`, `make_chunk_id`) for overlapping fixed-size character windowing with deterministic 32-char SHA-256 IDs and `tests/test_chunker.py`.
- **corpus-discovery-and-loaders** (2026-12-21): Implemented `src/agentic_rag/ingest/` (`discover.py` for containment-checked corpus discovery and `loaders.py` for text, Markdown, and PDF loading with `load_corpus`), `tests/helpers.py`, `tests/fixtures/encrypted.pdf`, `tests/test_discover.py`, and `tests/test_loaders.py`.
- **retrieval-stack-decision** (2026-12-21): Created `docs/retrieval-decisions.md` (verified M1–M4 comparison & decisions for `fastembed==0.9.1` / `BAAI/bge-small-en-v1.5`, stdlib `sqlite3` + `numpy==2.2.6`, `pypdf==7.4.2`), pinned `requirements.txt`, and updated `.env.example`.
- **text-cleaning-and-log-sanitization** (2026-12-21): Implemented `src/agentic_rag/tools/__init__.py`, `src/agentic_rag/tools/_text.py` (`clean_text`, `TRUNCATION_MARKER_TEMPLATE`), `src/agentic_rag/logtext.py` (`safe_log_text`, `DEFAULT_LOG_CHARS`), `tests/test_text.py`, and `tests/test_logtext.py`.
