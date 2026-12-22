# 14. Default Registry

- **Roadmap source**: `spec-roadmap.md`, Sprint 3 > Task 3.4 (subtasks 3.4.1 to 3.4.2)
- **Branch**: `feature/default-registry`
- **Estimate**: 3 h
- **Status**: Not started

## 1. Overview

One factory function builds the registry with exactly one tool, `search_documents`, bound to the settings, the embedder, the read-only store and a search budget. The CLI imports only this function from `tools`. Tests lock the tool set and scan the agent-side code for forbidden capabilities, so no one can add a write, delete or execute tool, or a path to re-indexing, by accident.

Business value: least privilege is enforced by a test, not by good intentions. The agent's only power is to search.

Relation to the roadmap: last task of Sprint 3. Used by the agent loop and CLI (Sprint 4) and the live runs (Sprint 6).

## 2. Goals and Non-Goals

**Goals**
- A single wiring point for the tool, the budget and the citation log.
- A test that fails if the tool set changes.
- A static test that fails if `tools/`, `agent.py` or `retrieval/` gain a forbidden filesystem, process or ingestion call.

**Non-goals**
- Adding new tools.
- Building the LLM client or the agent loop (Sprint 4).
- Scanning `ingest/` or `store.py`, which are the only code allowed to write (spec 09 and spec 10 have their own tests).

## 3. Functional Requirements

1. `tools/__init__.py` exposes `build_default_registry(settings: Settings, embedder: EmbeddingClient, store: ReadableStore, *, budget: SearchBudget | None = None, citations: CitationLog | None = None) -> ToolRegistry`.
2. When `budget` is `None` it creates `SearchBudget(settings.max_searches)`; when `citations` is `None` it creates a `CitationLog()`. A caller that needs the citation log (the agent's citation check, spec 20) passes its own and keeps the reference.
3. It creates a `ToolRegistry` and registers `search_documents` (from spec 13) with a `reset` callback that calls `budget.reset()` and `citations.reset()`, so `registry.begin_question()` clears both (spec 11).
4. The returned registry's `names()` equals `("search_documents",)`.
5. The registered schema's `parameters` is a valid JSON schema of type `object` with `additionalProperties: false`, and its `top_k` description names `settings.top_k` (no `maximum`, see spec 13; changed 2026-12-22).
6. `tools/__init__.py` imports only from `tools.registry`, `tools.search_documents`, `retrieval.citations`, `config`, `models`, the `EmbeddingClient` and `ReadableStore` protocols (for typing) and the standard library. It does not import `agent`, `llm`, `ingest` or `scripts`.
7. Building the registry twice returns two independent registries; there is no module-level state.
8. `tests/test_default_registry.py` asserts: the exact tool name tuple; a valid schema; that no tool name contains `delete`, `remove`, `write`, `create`, `exec`, `run`, `move`, `ingest`, `index`, `update` or `save`; that calling `execute("search_documents", {"query": "Q2 budget"})` with `FakeEmbedder` and an in-memory store built from the `corpus` fixture returns text containing `budget-q2.txt`; that `begin_question()` restores the budget and clears the citation log; that two calls to the factory share nothing; and that the factory works with a store stub that has only `query`, `count` and `metadata` (so the agent side needs no write method).
9. A static test parses every `.py` file under `src/agentic_rag/tools/` and `src/agentic_rag/retrieval/` (recursively), plus `src/agentic_rag/agent.py` or an `agent/` package when it exists, with `ast`, and fails if any of these appears in code: `os.remove`, `os.unlink`, `.unlink(`, `os.rmdir`, `.rmdir(`, `shutil.`, `os.rename`, `os.replace`, `.rename(`, `Path.replace`, `.write_text(`, `.write_bytes(`, `.mkdir(`, `.touch(`, `os.system`, `os.popen`, `subprocess`, `eval(`, `exec(`, `compile(`, `__import__`, `pickle`, `yaml.load`. The scan matches identifiers, attribute chains and imports, not raw text. So comments, docstrings and ordinary string literals (prompts, log messages) are never examined, and `photos.remove(x)`, `re.compile(...)`, `model.eval()` and `str.replace` are legitimate. `os.<name>` members match by prefix (so `os.removedirs` counts as `os.remove`), and `subprocess` and `pickle` match inside any identifier (so `asyncio.create_subprocess_shell` and `pd.read_pickle` count). `eval`, `exec`, `compile`, `__import__` and `__builtins__` are flagged as bare names, called or not.
10. The static test also fails if `open(` appears with a write mode (any mode string containing `w`, `a`, `x` or `+`), a non-literal mode, or `**kwargs`; if a scanned file imports or reaches `agentic_rag.ingest`, `scripts`, `shutil`, `subprocess`, `pickle`, `yaml`, `importlib`, `builtins`, `runpy`, `ctypes` or `sqlite3`; or if it uses the `agentic_rag.store` module in any way other than `from agentic_rag.store import ReadableStore, IndexMetadata, open_store`. Importing the store module itself, star imports, and names such as `create_store`, `remove_index_dir` and `VectorStore` are rejected, so the agent side has no path to ingestion, to a writable store or to deleting the index. A second test lists the public names in `store.py` and fails when one is not classified as read-only or write, so a new write function cannot slip in.
11. The static test asserts its own coverage: the list of scanned files includes `tools/search_documents.py`, `tools/registry.py`, `retrieval/search.py`, `retrieval/format.py` and `retrieval/citations.py`, and includes the agent whenever `agent.py` or `agent/` exists, so a moved or renamed package cannot make the scan pass on nothing. The forbidden rules live in one constant, `FORBIDDEN_RULES`, with a reason and a sample snippet for each; a test checks that every sample is flagged under its own rule id and that no detection table emits a rule id that is missing from the constant.

## 4. Non-Functional Requirements

- **Security**: the tool set is closed; adding a tool requires editing this spec and the test.
- **Performance**: building the registry takes under 20 ms.
- **Maintainability**: forbidden patterns are listed once, each with its reason.
- **Typing**: `mypy --strict` passes; the factory takes the read-only store type.

## 5. User Stories

**US-1: Wire the tool**
- Given validated `Settings`, an embedder and an opened store
- When the CLI calls `build_default_registry(settings, embedder, store)`
- Then it receives a registry holding exactly `search_documents`.

**US-2: Capability creep caught**
- Given a developer adds an `ingest_documents` or `delete_file` tool and registers it
- When the test suite runs
- Then `test_default_registry.py` fails.

**US-3: A forbidden call caught**
- Given a developer adds `Path.unlink()` to a retrieval module
- When the test suite runs
- Then the static scan fails and names the file and the pattern.

**US-4: Fresh question**
- Given a spent search budget and filled citation log
- When `registry.begin_question()` runs
- Then both are empty again.

## 6. Dependencies

- Specs 02 (`Settings`), 08 (`EmbeddingClient`), 09 (`ReadableStore`), 11 (registry), 12 (`CitationLog`), 13 (the tool and `SearchBudget`), and 03 (fakes, fixtures).
- Libraries: standard library.

## 7. Data Model and Key Entities

No entities. The factory holds no state; the budget and citation log belong to whoever created them.

## 8. Interface Contracts

```python
def build_default_registry(
    settings: Settings,
    embedder: EmbeddingClient,
    store: ReadableStore,
    *,
    budget: SearchBudget | None = None,
    citations: CitationLog | None = None,
) -> ToolRegistry: ...
```

## 9. Edge Cases and Error Handling

- **A `Settings` whose index no longer exists at call time**: the store is passed in already opened (spec 22 opens it at startup), so the factory does not touch disk; per-call failures come back as observations.
- **Building the registry twice**: two independent registries and, unless passed in, two independent budgets and logs.
- **`agent.py` not written yet**: the scan covers it, or an `agent/` package, only once it exists; the coverage assertion (requirement 11) names the files that must already exist.
- **The static test ignores** `tests/`, `scripts/`, `ingest/` and `store.py`, which have their own rules.
- **A comment, docstring or string literal that mentions a forbidden word**: ignored by the scan, so a `SYSTEM_PROMPT` or log message may say "subprocess" or "eval(". A forbidden call hidden inside an f-string expression is still code and is flagged.

## 10. Open Questions and Assumptions

- **Contradiction flagged**: the structure file lists `build_default_registry` without arguments, while the roadmap says it binds "the settings, embedder, store and search budget". This spec follows the roadmap: the embedder and the read-only store are arguments, so the factory never opens files, and optional `budget` and `citations` let the agent loop hold the citation log. Update `project-structure.md` when implementing.
- **Assumption**: the static test is a pragmatic guard against accidents, not a proof; code review remains necessary. It cannot see a computed name such as `getattr(os, name)(path)`, or an alias such as `import os as o`. Modules and names are banned broadly because nothing on the agent side needs `shutil`, `yaml`, `sqlite3` and the like.
- **Decision (during implementation)**: the scan reads the AST instead of raw text, which departs from the first draft of requirement 9 ("as text"). Reason: a text scan flagged `photos.remove(x)` and `re.compile(...)`, flagged any prompt string that mentioned `subprocess`, and missed `builtins.eval(x)`, `from shutil import rmtree` and `from agentic_rag import store`. Known, accepted false positives: a local function named `compile` or `exec`, `.touch`, `.mkdir` or `.rename` on a non-file object, and `x.open("a")` on a non-file object.
- **Assumption (inferred)**: names containing `ingest`, `index`, `update` or `save` are added to the forbidden tool-name list, because this project's extra risk is the agent reaching ingestion, not only the file operations from project 03.
- **Open**: `agent.py` will contain no filesystem code, but the CLI (`cli.py`) opens the store and reads `.env`. It is outside this scan by design; the spec for the CLI covers it.

## 11. Milestones

1. **M1** (1.5 h): the factory, the reset wiring and the wiring tests (3.4.1).
2. **M2** (1.5 h): the least-privilege tests, the tool-name check and the static scan (3.4.2).
