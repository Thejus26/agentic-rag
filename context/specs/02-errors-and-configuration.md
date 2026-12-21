# 02. Errors and Configuration

- **Roadmap source**: `spec-roadmap.md`, Sprint 1 > Task 1.2 (subtasks 1.2.1 to 1.2.5)
- **Branch**: `feature/errors-and-configuration`
- **Estimate**: 7.5 h
- **Status**: Not started

## 1. Overview

Define the exception hierarchy used everywhere, and load all settings and limits from the environment with validation. Both are foundations: ingestion, retrieval and the tools raise these errors, the agent decides which to catch, and every size cap comes from here instead of from inline numbers.

Business value: failures are explicit and typed, secrets never leak through error text, and an unsafe corpus or index folder is refused before ingestion can read or replace anything in it.

Relation to the roadmap: second task of Sprint 1. Specs 05 to 28 import from `errors.py` and `config.py`.

## 2. Goals and Non-Goals

**Goals**
- A small typed exception tree rooted at `RagError`, with no class that shadows a Python builtin.
- `Settings` loaded from the environment and `.env`, with defaults and overrides.
- Startup validation of the corpus and index folders and of the chunking limits.

**Non-goals**
- Corpus discovery and per-file checks during ingestion (spec 06).
- Choosing the embedding model, vector store or LLM provider (specs 05 and 15). This spec only carries their names and limits as settings.
- Mapping errors to CLI exit codes (spec 22).
- Reading or writing any document.

## 3. Functional Requirements

**Errors**
1. `errors.py` imports nothing from the package and defines: `RagError(Exception)`; `ToolError(RagError)` with subclasses `UnknownToolError`, `InvalidArgumentsError`, `ToolExecutionError`; `LLMError(RagError)` with subclasses `APIError`, `RateLimitError`, `LLMTimeoutError`; `EmbeddingError(RagError)`; `IngestError(RagError)`; `RetrievalIndexError(RagError)`; `MaxIterationsError(RagError)`; `ConfigError(RagError)`. The subclasses come from `context/coding-standards.md` section 5 (the structure file lists only the base classes).
2. `RetrievalIndexError` is not a `ToolError`. The registry and the loop map it to an error observation (specs 11 and 17).
3. Every class has a one-line docstring.
4. `MaxIterationsError` accepts `iterations: int` and exposes it as an attribute.
5. `raise X(...) from exc` preserves `__cause__` for every class.
6. No class in `errors.py` has the same name as a Python builtin exception (for example `IndexError`).

**Configuration**
7. `config.py` defines module constants named `DEFAULT_<SETTING>` for every setting with a default. These are fixed by the sources: `DEFAULT_MAX_ITERATIONS = 10`, `DEFAULT_MAX_OBSERVATION_CHARS = 8_000`, `DEFAULT_LLM_TIMEOUT_SECONDS = 30.0`, `DEFAULT_LLM_MAX_RETRIES = 2`, `DEFAULT_EMBEDDING_TIMEOUT_SECONDS = 30.0`, `DEFAULT_EMBEDDING_MAX_RETRIES = 2`, `DEFAULT_MAX_RESPONSE_BYTES` (5 MB). The remaining defaults are provisional starting values chosen at implementation: `DEFAULT_MAX_SEARCHES`, `DEFAULT_TOP_K`, `DEFAULT_CHUNK_SIZE`, `DEFAULT_CHUNK_OVERLAP`, `DEFAULT_MAX_CHUNK_CHARS`, `DEFAULT_MAX_INGEST_FILE_BYTES`, `DEFAULT_MAX_PDF_PAGES`. They are tuned in specs 05 and 25.
8. `Settings` is a frozen dataclass with fields `llm_api_key: str` (excluded from `repr`), `embedding_api_key: str | None` (excluded from `repr`), `model_name: str`, `embedding_model: str`, `corpus_dir: Path`, `index_dir: Path`, `max_iterations`, `max_searches`, `top_k`, `chunk_size`, `chunk_overlap`, `max_chunk_chars`, `max_observation_chars`, `max_ingest_file_bytes`, `max_pdf_pages`, `llm_timeout_seconds`, `llm_max_retries`, `embedding_timeout_seconds`, `embedding_max_retries`, `max_response_bytes`.
9. `load_settings(env: Mapping[str, str] | None = None) -> Settings` reads `.env` with `python-dotenv` (`dotenv_values`) when `env` is `None`, otherwise only the given mapping, so tests never read a real `.env`.
10. Environment variables: `LLM_API_KEY`, `MODEL_NAME`, `EMBEDDING_MODEL`, `CORPUS_DIR`, `INDEX_DIR` (all required), `EMBEDDING_API_KEY` (optional, for a provider that differs from the LLM provider), and optional overrides `MAX_ITERATIONS`, `MAX_SEARCHES`, `TOP_K`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `MAX_CHUNK_CHARS`, `MAX_OBSERVATION_CHARS`, `MAX_INGEST_FILE_BYTES`, `MAX_PDF_PAGES`, `LLM_TIMEOUT_SECONDS`, `LLM_MAX_RETRIES`, `EMBEDDING_TIMEOUT_SECONDS`, `EMBEDDING_MAX_RETRIES`.
11. A missing or whitespace-only required variable raises `ConfigError` naming the variable but never printing any value.
12. A numeric override that is not a positive number (`0`, negative, text) raises `ConfigError` naming the variable only. `CHUNK_OVERLAP`, `LLM_MAX_RETRIES` and `EMBEDDING_MAX_RETRIES` may be `0`.
13. Cross-field rules, each raising `ConfigError` naming the variables: `CHUNK_OVERLAP` must be smaller than `CHUNK_SIZE`; `MAX_CHUNK_CHARS` must be less than or equal to `MAX_OBSERVATION_CHARS` (inferred, by analogy with project 03).
14. A relative `CORPUS_DIR` or `INDEX_DIR` is resolved against the project root (the folder holding `pyproject.toml`, found from the location of `config.py`).
15. `CORPUS_DIR` must exist and be a directory, and is stored resolved (absolute, symlinks followed).
16. `CORPUS_DIR` is refused (`ConfigError`) if it is a filesystem root (its parent equals itself) or equals the user's home folder.
17. `INDEX_DIR` need not exist yet (ingestion creates it, spec 10), but if it exists it must be a directory. It is stored resolved.
18. `INDEX_DIR` is refused if it is a filesystem root, or is, or contains, the user's home folder or the project root; and if it is the same folder as `CORPUS_DIR`, inside it, or contains it. Ingestion replaces the index on every full rebuild, so it must never overlap the documents, nor be an ancestor of folders it could wipe (inferred; "or contains" added after the spec 02 review).
19. No limit appears as an inline number elsewhere in `src/`.
20. `tests/test_errors.py` checks the inheritance tree, the builtin-name rule, the docstrings, the `iterations` attribute and that `raise ... from exc` keeps the cause. `tests/test_config.py` uses a monkeypatched environment or an explicit mapping, never a real `.env`, and covers: defaults; each override; missing and whitespace-only required values; non-numeric, zero and negative limits; the zero-allowed settings; each cross-field rule; relative and absolute paths; a corpus that is a file, missing, a filesystem root or the home folder; an index folder that is missing (accepted), a file, the project root, inside the corpus, containing the corpus, or equal to it; and that no message or `repr(Settings)` contains a value.

## 4. Non-Functional Requirements

- **Security**: no `ConfigError` message, `repr(Settings)` or log line contains an API key or any variable value.
- **Safety**: an unsafe corpus or index folder is refused at load time, before any ingestion code runs.
- **Determinism**: `load_settings` with an explicit mapping depends on no ambient state except the filesystem checks in requirements 15 to 18.
- **Performance**: `load_settings` completes in under 50 ms.
- **Typing**: `mypy --strict` passes; no `Any` in the public signatures.

## 5. User Stories

**US-1: Missing key**
- Given an environment without `LLM_API_KEY`
- When `load_settings` runs
- Then it raises `ConfigError` whose message names `LLM_API_KEY` and contains no other variable's value.

**US-2: Unsafe corpus**
- Given `CORPUS_DIR=C:\`
- When `load_settings` runs
- Then it raises `ConfigError` stating the folder is a filesystem root.

**US-3: Index overlapping the documents**
- Given `INDEX_DIR` set to a folder inside `CORPUS_DIR`
- When `load_settings` runs
- Then it raises `ConfigError` naming `INDEX_DIR` and `CORPUS_DIR`.

**US-4: Override a limit**
- Given `TOP_K=3` in the environment
- When `load_settings` runs
- Then `settings.top_k == 3`.

**US-5: Bad chunking**
- Given `CHUNK_SIZE=500` and `CHUNK_OVERLAP=500`
- When `load_settings` runs
- Then it raises `ConfigError` naming both variables.

## 6. Dependencies

- Spec 01 (environment).
- Libraries: `python-dotenv`, standard library (`dataclasses`, `pathlib`, `os`).

## 7. Data Model and Key Entities

```
RagError
├── ToolError
│   ├── UnknownToolError
│   ├── InvalidArgumentsError
│   └── ToolExecutionError
├── LLMError
│   ├── APIError
│   ├── RateLimitError
│   └── LLMTimeoutError
├── EmbeddingError
├── IngestError
├── RetrievalIndexError
├── MaxIterationsError(iterations)
└── ConfigError
```

`Settings` (frozen dataclass): fields listed in requirement 8. Constants: the `DEFAULT_*` values in requirement 7.

## 8. Interface Contracts

```python
def load_settings(env: Mapping[str, str] | None = None) -> Settings: ...
```

Raises `ConfigError` only. Reads the filesystem only to resolve and check the corpus and index folders.

## 9. Edge Cases and Error Handling

- Whitespace-only values for required variables count as missing.
- `CORPUS_DIR` pointing at a file, a missing path, or a path that is a symlink to a filesystem root: `ConfigError` (the resolved path is checked).
- `CORPUS_DIR` or `INDEX_DIR` with a trailing separator or mixed slashes: accepted and normalised.
- `.env` absent: not an error if the variables are in the process environment.
- Very large numeric overrides: accepted (no upper bound), since no source states one.
- Case differences of Windows paths do not defeat the home-folder, overlap or project-root checks (compare resolved paths with `os.path.normcase`).
- `INDEX_DIR` that is a symlink: the resolved target is checked, so a link into the corpus is refused.
- An empty `EMBEDDING_API_KEY` is treated as not set. A blank numeric override (`TOP_K=`) is likewise treated as not set and uses the default.
- A path that cannot be resolved or inspected (NUL byte, symlink loop, permissions, unknown home folder): `ConfigError` naming only the variable; the underlying `OSError`/`ValueError` is not chained, because its text carries a host path or the raw value.
- A numeric parse failure is raised `from None` for the same reason: the `ValueError` text contains the raw value.

## 10. Open Questions and Assumptions

- **Assumption**: the provisional defaults in requirement 7 are starting points; the overview leaves chunk size, overlap and `TOP_K` open (roadmap open question 3). Spec 05 sets the first values and spec 25 fixes them by measurement.
- **Assumption**: `CHUNK_SIZE` and `CHUNK_OVERLAP` are measured in characters, not tokens (inferred, consistent with the character caps elsewhere).
- **Assumption**: `DEFAULT_MAX_RESPONSE_BYTES` is 5 MB (taken here as `5 * 1024 * 1024` bytes); the standards say "5 MB" without defining it.
- **Assumption**: `LLM_API_KEY` is required. If the chosen provider needs no key (for example a local model), spec 15 relaxes this.
- **Assumption**: `EMBEDDING_API_KEY` is optional and only used when the embedding provider differs from the LLM provider (`code-build.md` section 2); spec 05 may make it required or remove it.
- **Open**: whether `MAX_CHUNK_CHARS` should also be at least `CHUNK_SIZE`. Not required here; spec 25 revisits it when chunk size is fixed.
- **Open**: roadmap open questions 8 and 9 touch this spec only indirectly (provider and search-budget reset); they do not change these requirements.

## 11. Milestones

1. **M1** (1 h): `errors.py` and `tests/test_errors.py` (1.2.1).
2. **M2** (1.5 h): constants and `Settings` in `config.py` (1.2.2).
3. **M3** (2 h): `load_settings` with validation (1.2.3).
4. **M4** (1.5 h): corpus, index and chunking validation (1.2.4).
5. **M5** (1.5 h): `tests/test_config.py` (defaults, overrides, missing, invalid, unsafe paths) (1.2.5).
