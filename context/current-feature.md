# Current Feature: tool-registry

## Status

In Progress

## Goals

Source spec: `context/specs/11-tool-registry.md` (roadmap Sprint 3 > Task 3.1, subtasks 3.1.1 to 3.1.4). Branch: `feature/tool-registry`. Estimate 6.5 h.

The registry is the boundary where untrusted model output (tool name and arguments) is checked before any tool code runs. It stores each tool's schema and function, validates arguments, runs the tool, and converts every failure into a typed `ToolError` with the cause chained.

### Deliverables

1. `src/agentic_rag/tools/registry.py`: `ToolFunction`, `ToolRegistry`, constants `INDEX_UNAVAILABLE_MESSAGE`, `EMBEDDING_UNAVAILABLE_MESSAGE`, `MAX_TOOL_NAME_LOG_CHARS = 64`.
2. `requirements.txt`: add pinned `jsonschema==4.26.0` with a comment recording the choice (jsonschema over pydantic, because tool schemas are already JSON schemas sent to the model).
3. `requirements-dev.txt`: add pinned `types-jsonschema==4.26.0.20261220`.
4. `context/project-overview.md` (Stack): record the `jsonschema` decision. Also update the "Added later" note in `context/code-build.md` line 57 if it now reads as stale.
5. `tests/test_registry.py`: offline tests (see Test Scenarios).

### Key Signatures

```python
ToolFunction = Callable[[dict[str, Any]], str]

INDEX_UNAVAILABLE_MESSAGE = "the document index is not available"
EMBEDDING_UNAVAILABLE_MESSAGE = "the search service is not available"
MAX_TOOL_NAME_LOG_CHARS = 64

class ToolRegistry:
    def register(self, schema: ToolSchema, function: ToolFunction, *,
                 reset: Callable[[], None] | None = None) -> None: ...
    def schemas(self) -> tuple[ToolSchema, ...]: ...
    def names(self) -> tuple[str, ...]: ...
    def begin_question(self) -> None: ...
    def execute(self, name: str, arguments: object) -> str: ...
```

Existing code this builds on (verified, not to be changed):
- `agentic_rag.models.ToolSchema`: frozen dataclass `(name: str, description: str, parameters: dict[str, Any])`; empty name raises `ValueError`.
- `agentic_rag.errors`: `ToolError(RagError)` with `UnknownToolError`, `InvalidArgumentsError`, `ToolExecutionError`; also `RetrievalIndexError(RagError)` and `EmbeddingError(RagError)` (neither is a `ToolError`).
- `agentic_rag.logtext.safe_log_text(value: object, max_chars: int = 80) -> str`: never raises, single-line, bounded, ends with `...` when truncated.
- `agentic_rag/tools/__init__.py` currently holds only a docstring. `build_default_registry` belongs to spec 14, not here.

### Behaviour (spec section 3, numbered as in the spec)

- **register (2)**: duplicate `schema.name` -> `ValueError`. `parameters` checked with `Draft202012Validator.check_schema` (invalid -> `ValueError`) and must have `"type": "object"` (else `ValueError`). Compile the validator once, here.
- **schemas / names (3)**: registration order.
- **begin_question (4)**: call each `reset` once, in registration order; do not catch exceptions.
- **execute (5-15)**, in this order:
  1. `name` not a registered string -> `UnknownToolError("unknown tool '<safe_log_text(name, 64)>'")`; non-string name -> fixed `unknown tool`.
  2. `arguments` not a `dict` (list, `str`, `None`) -> `InvalidArgumentsError("arguments must be a JSON object")`.
  3. Validate with the compiled validator. Report the error whose argument path sorts first (deterministic). Message built from the failing keyword and schema property names only: `invalid arguments for '<name>': 'query' is a required property`, `... 'top_k' violates 'maximum'`, `... unexpected argument` (no key names). Never include an argument value.
  4. Call the function with `dict(arguments)` (shallow copy).
  5. `ToolError` -> re-raised unchanged. `RetrievalIndexError` -> `ToolExecutionError(INDEX_UNAVAILABLE_MESSAGE)` from exc. `EmbeddingError` -> `ToolExecutionError(EMBEDDING_UNAVAILABLE_MESSAGE)` from exc. Any other `Exception` -> `ToolExecutionError(f"tool '{name}' failed ({type(exc).__name__})")` from exc, no exception text. `BaseException` is not caught.
  6. Non-`str` result -> `ToolExecutionError("tool '<name>' returned a non-text result")`.
  7. One `DEBUG` log line per execution: sanitized name, outcome class, duration. Never log arguments.
- No `eval`, `exec` or dynamic import on the name or arguments.

### Errors

| Raised | When | Surfaced as |
|---|---|---|
| `ValueError` | duplicate name, invalid schema, non-object schema (registration) | programming error, propagates |
| `UnknownToolError` | unregistered or non-string name | `Error: ...` observation (agent loop, Sprint 4) |
| `InvalidArgumentsError` | non-dict args, schema violation | observation |
| `ToolExecutionError` | mapped index/embedding errors, wrapped exceptions, non-text result | observation |
| any `ToolError` from a tool | passed through | observation |
| exception from a `reset` callback | propagates out of `begin_question` | bug, not an observation |

### Tool Schema

Not a tool feature. Example schema used in tests (mirrors spec 13's `search_documents` shape):

```python
ToolSchema(
    name="search_documents",
    description="Search the indexed documents.",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "minLength": 1, "maxLength": 500},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 10},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
)
```

### Test Scenarios (`tests/test_registry.py`, no LLM, no network)

1. Normal call returns the tool's string.
2. Duplicate name -> `ValueError`.
3. Invalid JSON schema (e.g. `{"type": "nope"}`) -> `ValueError`.
4. Non-object schema (`{"type": "string"}`) -> `ValueError`.
5. Unknown tool -> `UnknownToolError`, tool not run.
6. Tool name with control characters, and one over 64 chars: message single-line and bounded.
7. Non-string tool name (`None`, `42`) -> `unknown tool`.
8. Non-object arguments (list, `str`, `None`) -> `InvalidArgumentsError("arguments must be a JSON object")`.
9. Missing required field -> message names `query`.
10. Wrong type, extra property (`additionalProperties: false`), value above `maximum`, string above `maxLength`: each rejected, tool not run, message value-free.
11. Several violations -> deterministic message (alphabetically first argument path).
12. `ToolError` raised by the tool passes through as the same object.
13. `OSError` and `KeyError` wrapped as `ToolExecutionError` with `__cause__` set and no exception text in the message.
14. `RetrievalIndexError` and `EmbeddingError` -> fixed wording, `__cause__` set, no path or provider text.
15. Non-text result (`None`, `bytes`) -> `ToolExecutionError`.
16. `begin_question`: callbacks run once each in registration order; no callbacks -> no-op; a raising callback propagates.
17. The tool receives a copy: mutating it does not change the caller's dict.
18. `schemas()` and `names()` keep registration order.
19. Sweep: no raised message contains a sentinel argument value or sentinel exception text.
20. `KeyboardInterrupt` from a tool is not caught.
21. A `DEBUG` log line is emitted (via `caplog`) and contains no argument value.

### Definition of Done

- `.\.venv\Scripts\python.exe -m pytest -q`, `-m ruff check .`, `-m ruff format --check .` and `-m mypy src` all pass.
- Overhead under 2 ms per call for arguments under 1 KB (spot check, not a test).

## Notes

### Boundaries

- **Imports**: `registry.py` imports only `models`, `errors`, `logtext`, `jsonschema` and the standard library. It must not import `agent`, `llm`, `store`, `embeddings`, `retrieval` or any tool module.
- **Not in scope**: the tools' own logic (spec 13), `Error: ...` observation text (agent loop), parallel execution, any global argument-length cap (each tool's schema bounds its own inputs), `build_default_registry` (spec 14), calling `begin_question` (agent loop spec).
- **Caller contract**: `Agent.run` must call `registry.begin_question()` at the start of each question (inferred in spec section 10).
- **Config values**: none read from `Settings`; `MAX_TOOL_NAME_LOG_CHARS = 64` is a module constant. No timeouts or iteration limits here.

### Design decisions to explain (learning project)

- **jsonschema over pydantic**: the schema is already JSON and goes to the model unchanged, so one source of truth. Record the decision in `requirements.txt` and `project-overview.md`.
- **Value-free messages**: build text from `error.validator` (the keyword) and the failing path, never from `error.message`, because that text embeds the offending value. For `required`, take the property name from the schema's `required` list rather than from the instance. For `additionalProperties`, emit `unexpected argument` with no key names.
- **Error ordering**: `sorted(validator.iter_errors(args), key=...)` on the joined `absolute_path`, with a stable tiebreak on the keyword, so the message is deterministic.
- **Generic exception wrapping**: only the exception class name is included, because `OSError` text can carry host paths (see `python-standards.md`, Errors).
- **`jsonschema` is already installed in `.venv`** (4.26.0, the latest). Pin that version. `types-jsonschema` latest is `4.26.0.20261220`. Install via `.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt` after editing.

### Watch-outs

- `format` keywords are not enforced by default in `Draft202012Validator`; do not rely on them.
- `bool` is an `int` in Python, but jsonschema's `integer` check rejects `True`; add a test for `top_k: True` only if the behaviour is confirmed.
- Resolve `required` names safely: if the schema has no `required` list, fall back to the generic `'<path>' violates 'required'` form.
- `$ref` in a tool schema may trigger remote resolution; the registry does not support it (tool schemas here are self-contained). Do not add a retriever.
- Keep ruff rule `S` happy: no `assert` in `src`, no `# noqa` without a reason.

## History

<!-- Newest first. Add an entry here when a feature is completed; older entries move to feature-history.md -->
- **indexer-and-ingest-script** (2026-12-21): Implemented `src/agentic_rag/ingest/indexer.py` (`IngestReport`, `ingest_corpus` with build-then-swap atomic replacement), `remove_index_dir` in `src/agentic_rag/store.py`, `scripts/ingest.py` CLI, and offline tests in `tests/test_indexer.py` and `tests/test_ingest_script.py`.
- **vector-store** (2026-12-21): Implemented `src/agentic_rag/store.py` (`IndexMetadata`, `ReadableStore`, `VectorStore`, `create_store`, `open_store` backed by `sqlite3` + `numpy`), `InMemoryVectorStore` in `tests/fakes.py`, `tests/test_store.py`, and documented format/limits in `docs/retrieval-decisions.md` and `README.md`.
- **embedding-client** (2026-12-21): Implemented `src/agentic_rag/embeddings.py` (`EmbeddingClient`, `FastEmbedClient`, `build_embedding_client`), `EMBEDDING_BATCH_SIZE` and `default_model_cache_dir()` in `src/agentic_rag/config.py`, and offline stub-model tests in `tests/test_embeddings.py`.
- **chunking** (2026-12-21): Implemented `src/agentic_rag/ingest/chunker.py` (`chunk_text`, `make_chunk_id`) for overlapping fixed-size character windowing with deterministic 32-char SHA-256 IDs and `tests/test_chunker.py`.
- **corpus-discovery-and-loaders** (2026-12-21): Implemented `src/agentic_rag/ingest/` (`discover.py` for containment-checked corpus discovery and `loaders.py` for text, Markdown, and PDF loading with `load_corpus`), `tests/helpers.py`, `tests/fixtures/encrypted.pdf`, `tests/test_discover.py`, and `tests/test_loaders.py`.
