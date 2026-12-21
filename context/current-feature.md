# Current Feature

## Status

Not Started

## Goals

<!-- Define measurable criteria and deliverables for the current feature -->

## Notes

<!-- Design constraints, module boundaries, API behavior, or tool-schema requirements -->

## History

<!-- Newest first. Add an entry here when a feature is completed; older entries move to feature-history.md -->
- **retrieval-stack-decision** (2026-12-21): Created `docs/retrieval-decisions.md` (verified M1–M4 comparison & decisions for `fastembed==0.9.1` / `BAAI/bge-small-en-v1.5`, stdlib `sqlite3` + `numpy==2.2.6`, `pypdf==7.4.2`), pinned `requirements.txt`, and updated `.env.example`.
- **text-cleaning-and-log-sanitization** (2026-12-21): Implemented `src/agentic_rag/tools/__init__.py`, `src/agentic_rag/tools/_text.py` (`clean_text`, `TRUNCATION_MARKER_TEMPLATE`), `src/agentic_rag/logtext.py` (`safe_log_text`, `DEFAULT_LOG_CHARS`), `tests/test_text.py`, and `tests/test_logtext.py`.
- **shared-types-and-test-harness** (2026-12-21): Implemented `src/agentic_rag/models.py` (frozen dataclasses and validation), `tests/fakes.py` (`FakeLLM`, `FakeEmbedder`, `assert_history_valid`, response builders), `tests/conftest.py` (`Corpus`, `corpus`, `index_dir`), and tests (`test_models.py`, `test_fakes.py`, `test_corpus_fixture.py`).
- **errors-and-configuration** (2026-12-21): Implemented `src/agentic_rag/errors.py` (exception hierarchy), `src/agentic_rag/config.py` (`DEFAULT_*` constants, frozen `Settings`, `load_settings` with validation), `tests/test_errors.py`, `tests/test_config.py`, and updated `.env.example`.
- **environment-and-tooling** (2026-12-21): Created `.venv/`, pinned `requirements.txt` and `requirements-dev.txt`, configured `pyproject.toml`, `src/agentic_rag/__init__.py`, `.env.example`, `.gitignore`, `tests/test_package.py`, throwaway `data/corpus/`, initialized `main`, and published to `https://github.com/Thejus26/agentic-rag`.
