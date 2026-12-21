# Current Feature: retrieval-stack-decision

## Status

In Progress

## Goals

Source spec: `context/specs/05-retrieval-stack-decision.md` (roadmap Sprint 2 > Task 2.1, subtasks 2.1.1 to 2.1.4, 7 h). Branch: `feature/retrieval-stack-decision`.

This is a **decision task**, not an implementation task. The embedder, vector store and PDF extractor choices belong to the user. Lay out the options, recommend one, and **stop for the user's answer** before recording a decision or pinning packages. The only application code allowed is `config.py` default values (spec req. 17).

### Deliverables

1. **`docs/retrieval-decisions.md`** (new; `docs/` does not exist yet, create it). Required headings, in this order: `Context`, `Embedding options`, `Vector store options`, `PDF extractor and corpus rules`, `Decision`, `Accepted risks`, `Consequences for the code and tests`, `Provisional retrieval defaults`. Specs 20 and 25 append `Relevance check` and `Measured results` later.
   - **Embedding options (M1, 2 h)**: at least one local model and one hosted API. One row per criterion: vector size; cost; works offline; does document text leave the machine; max input length vs a chunk; batch and rate limits; Windows install effort (wheels, model download size, first-run download); speed on the sample corpus; API key needed (decides `EMBEDDING_API_KEY`); determinism across runs; license. Ends with a recommendation in at most 5 sentences.
   - **Vector store options (M2, 2 h)**: Chroma, FAISS and a SQLite-based store. Criteria: persistence format and location; per-chunk metadata storage (source, page, chunk ID, text); distance metric and which direction is "more similar"; query API; full-rebuild replacement; whether loading executes pickle or other untrusted code; wheels for Python 3.10.7 on Windows 11; extra dependencies; embedded vs server; whether embedding model name, vector size and chunking settings can be stored with the index (spec 09 needs this). Recommendation in at most 5 sentences.
   - **PDF extractor and corpus rules (M3, 1.5 h)**: at least two extractors. Criteria: text quality per page; encrypted-file detection; empty (scanned) page detection; exception types on corrupt files; page count before extraction; speed; pure Python vs native; memory; license. Corpus rules: PDF, plain text and Markdown only; dev and tests use `data/corpus/` throwaway docs and `tmp_path`; real or private documents only with the user's explicit say-so; scanned PDFs skipped with a warning, no OCR.
   - **Decision / Accepted risks / Consequences / Provisional defaults (M4, 1.5 h)**: user's choice per component with date, reasons and a "Revisit when" line; what the choices do not cover; what changes if each choice is reversed (index rebuild, spec 09 raises `RetrievalIndexError` on mismatch); hosted embedder => text is sent to the provider and the README must say so (spec 28), local embedder => model download size and file location.
2. **Every library or service claim** is checked with the `/research` skill (official docs), with source, date and version written next to it. Unverified claims are removed or marked unverified.
3. **Apply the decision** (only after the user has chosen):
   - `context/project-overview.md` (Stack, Open questions) and `context/project-structure.md` (section 6 and the module table): update, mark the matching open questions "Resolved" with a pointer to `docs/retrieval-decisions.md`.
   - `requirements.txt`: pin chosen packages with `==` (currently only `python-dotenv==1.2.4`). `requirements-dev.txt`: type stubs if needed. `pyproject.toml`: narrow `[[tool.mypy.overrides]]` for any untyped package.
   - `.env.example`: update `EMBEDDING_MODEL`, and `EMBEDDING_API_KEY` (keep or drop, depending on the embedder). `context/code-build.md` section 2: update.
   - `src/agentic_rag/config.py` and `.env.example`: provisional `DEFAULT_CHUNK_SIZE`, `DEFAULT_CHUNK_OVERLAP`, `DEFAULT_TOP_K`, `DEFAULT_MAX_CHUNK_CHARS` (and optionally `DEFAULT_MAX_SEARCHES`, `DEFAULT_MAX_INGEST_FILE_BYTES`, `DEFAULT_MAX_PDF_PAGES`), marked provisional, agreed with the user.
4. **Verification**: `pip install -r requirements.txt` succeeds in a **clean venv** and each pinned package imports. Record any install failure in the table with the error and consider the next option.

### Key Signatures

No new signatures. Existing code this task touches (from `src/agentic_rag/config.py`):

| Item | Current value / shape |
|---|---|
| `DEFAULT_CHUNK_SIZE` | `1000` (characters) |
| `DEFAULT_CHUNK_OVERLAP` | `200` |
| `DEFAULT_TOP_K` | `5` |
| `DEFAULT_MAX_CHUNK_CHARS` | `2000` |
| `DEFAULT_MAX_OBSERVATION_CHARS` | `8_000` |
| `DEFAULT_MAX_SEARCHES` | `5` |
| `DEFAULT_MAX_INGEST_FILE_BYTES` | `10 * 1024 * 1024` |
| `DEFAULT_MAX_PDF_PAGES` | `200` |
| `Settings.embedding_api_key` | `str \| None` (so an empty key is already allowed for a local embedder) |
| `Settings.embedding_model` | `str` |
| `load_settings(env: Mapping[str, str] \| None = None) -> Settings` | already raises `ConfigError` if `CHUNK_OVERLAP >= CHUNK_SIZE` or `MAX_CHUNK_CHARS > MAX_OBSERVATION_CHARS` |

Spec 02 already set starting values, so spec 05 confirms or adjusts them against the chosen embedder's max input length rather than inventing new ones.

### Errors

No new exception classes. For the record, the later specs rely on these `RagError` subclasses: `RetrievalIndexError` (index missing, empty or built with a different embedder/chunking; spec 09), `EmbeddingError` (spec 08), `IngestError` (specs 06, 10). `ConfigError` stays the surface for invalid defaults.

### Tool Schema

Not applicable (no tool is added in this task).

### Test Scenarios

No new pytest cases (spec 05 writes no application code beyond defaults). Verification is by evidence:

1. Existing suite still passes after the defaults and `.env.example` edits: `.\.venv\Scripts\python.exe -m pytest -q`, `-m ruff check .`, `-m ruff format --check .`, `-m mypy src`.
2. `tests/test_config.py` still passes with any changed `DEFAULT_*` value; update an assertion only if it hard-codes an old default.
3. Clean-venv check: create a throwaway venv in the scratchpad directory, run `pip install -r requirements.txt` there, import each pinned package, then delete it. Never test installs in the project `.venv` before the user has agreed to the pins.
4. Document check: all 8 required headings present, every comparison table has one row per listed criterion, each recommendation is at most 5 sentences, no unverified claim left unmarked.

## Notes

### Workflow and decision gates

- **Gate 1 (after M1 to M3)**: present the three comparisons and recommendations, then ask the user to choose embedder, vector store and PDF extractor. Do not write the `Decision` section, pin packages or edit the context docs before the answer.
- **Gate 2 (before applying)**: agree the provisional chunking values with the user.
- Open question blocking spec 08: local vs hosted embedder. The sources name none. No assumption is made.
- Assumed outcome (spec req. 10): embedded, file-based store with no server process; PDF extractor exposing per-page text, page count and encrypted-file detection. If the user prefers a server-based store, spec 09 and `code-build.md` section 6 change.
- Open: whether `EMBEDDING_API_KEY` stays a separate key (depends on whether the embedder and the LLM share a provider).
- Open (roadmap Q1): which real documents form the corpus. Development uses the throwaway samples only.

### Constraints from project rules

- Python is **3.10.7** on Windows 11. Every candidate package needs wheels for it; a package that fails to install is marked failed in the table with the error.
- All Python runs through `.venv` (see `.claude/rules/build.md`). The clean-venv install test uses `python -m venv <scratchpad path>` (the one allowed global use), then that venv's own interpreter.
- Do not add a dependency the overview does not list. Pin with `==`. Agent frameworks (LangChain, LlamaIndex, etc.) are out of scope, so a library from that family is not a valid embedder or store wrapper.
- If the chosen store persists with pickle (FAISS index metadata, for example), the loader may only read index files this project wrote itself, and the line carries `# unsafe-ok: <reason>` (`.claude/rules/python-standards.md`). Record this under `Accepted risks`.
- Never ingest or touch real documents. Never log or write secrets. Tests never call a real embedding API.
- No absolute host paths in the document; use project-relative paths.

### Module boundaries and later dependents

- Spec 06 (loaders) depends on the extractor's per-page text, page count, encrypted detection and corrupt-file exceptions.
- Spec 07 (chunker) depends on the provisional character-based chunk size and overlap.
- Spec 08 (embedder) is blocked until the embedder is chosen. Its `EMBEDDING_API_KEY` handling follows from the `Decision`.
- Spec 09 (store) depends on the store choice and on being able to store embedding model name, vector size and chunking settings with the index.
- Spec 25 replaces the provisional numbers by measurement.

### Milestones

M1 embedding comparison (2 h), M2 vector store comparison (2 h), M3 PDF extractor and corpus rules (1.5 h), M4 decisions, doc updates, pins, defaults (1.5 h).

## History

<!-- Newest first. Add an entry here when a feature is completed; older entries move to feature-history.md -->
- **text-cleaning-and-log-sanitization** (2026-12-21): Implemented `src/agentic_rag/tools/__init__.py`, `src/agentic_rag/tools/_text.py` (`clean_text`, `TRUNCATION_MARKER_TEMPLATE`), `src/agentic_rag/logtext.py` (`safe_log_text`, `DEFAULT_LOG_CHARS`), `tests/test_text.py`, and `tests/test_logtext.py`.
- **shared-types-and-test-harness** (2026-12-21): Implemented `src/agentic_rag/models.py` (frozen dataclasses and validation), `tests/fakes.py` (`FakeLLM`, `FakeEmbedder`, `assert_history_valid`, response builders), `tests/conftest.py` (`Corpus`, `corpus`, `index_dir`), and tests (`test_models.py`, `test_fakes.py`, `test_corpus_fixture.py`).
- **errors-and-configuration** (2026-12-21): Implemented `src/agentic_rag/errors.py` (exception hierarchy), `src/agentic_rag/config.py` (`DEFAULT_*` constants, frozen `Settings`, `load_settings` with validation), `tests/test_errors.py`, `tests/test_config.py`, and updated `.env.example`.
- **environment-and-tooling** (2026-12-21): Created `.venv/`, pinned `requirements.txt` and `requirements-dev.txt`, configured `pyproject.toml`, `src/agentic_rag/__init__.py`, `.env.example`, `.gitignore`, `tests/test_package.py`, throwaway `data/corpus/`, initialized `main`, and published to `https://github.com/Thejus26/agentic-rag`.
