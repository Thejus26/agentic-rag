# Current Feature

## Status

Not Started

## Goals

<!-- Populated by /feature load -->

## Notes

<!-- Design constraints, module boundaries, API behavior -->

## History

<!-- Newest first. Add an entry here when a feature is completed; older entries move to feature-history.md -->
- **shared-types-and-test-harness** (2026-12-21): Implemented `src/agentic_rag/models.py` (frozen dataclasses and validation), `tests/fakes.py` (`FakeLLM`, `FakeEmbedder`, `assert_history_valid`, response builders), `tests/conftest.py` (`Corpus`, `corpus`, `index_dir`), and tests (`test_models.py`, `test_fakes.py`, `test_corpus_fixture.py`).
- **errors-and-configuration** (2026-12-21): Implemented `src/agentic_rag/errors.py` (exception hierarchy), `src/agentic_rag/config.py` (`DEFAULT_*` constants, frozen `Settings`, `load_settings` with validation), `tests/test_errors.py`, `tests/test_config.py`, and updated `.env.example`.
- **environment-and-tooling** (2026-12-21): Created `.venv/`, pinned `requirements.txt` and `requirements-dev.txt`, configured `pyproject.toml`, `src/agentic_rag/__init__.py`, `.env.example`, `.gitignore`, `tests/test_package.py`, throwaway `data/corpus/`, initialized `main`, and published to `https://github.com/Thejus26/agentic-rag`.
