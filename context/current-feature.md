# Current Feature: vector-store

## Status

In Progress

## Goals

Source: `context/specs/09-vector-store.md` (roadmap Sprint 2, Task 2.5; branch `feature/vector-store`; 9 h).

Persist chunks and their vectors under `INDEX_DIR`, rank by cosine similarity, record how the index was built, and refuse a missing, empty, unreadable or mismatched index with a clear `RetrievalIndexError`.

### Deliverables

1. `src/agentic_rag/store.py` (new):
   - `SCHEMA_VERSION = 1`, fixed file-name constants (`INDEX_DB_NAME = "index.db"`, plus SQLite's transient `index.db-journal`), and a tuple `INDEX_FILE_NAMES` listing every name the store may own.
   - `IndexMetadata` (frozen dataclass), `ReadableStore` and `VectorStore` protocols.
   - Concrete store backed by stdlib `sqlite3` + `numpy==2.2.6` (decision in `docs/retrieval-decisions.md`): a `chunks` table (`id`, `source`, `page`, `chunk_index`, `text`, `embedding BLOB` as little-endian float32) and an `index_meta` table.
   - `create_store(...)` and `open_store(...)`.
2. `tests/fakes.py`: add `InMemoryVectorStore` (same protocol, no disk; `save()` is a no-op).
3. `tests/test_store.py` (new): the protocol tests are written once and parametrised over `InMemoryVectorStore` and the concrete store; the persistence, mismatch, replace and static-scan tests run against the concrete store.
4. `docs/retrieval-decisions.md`: note the on-disk format, the file-name list, the "no pickle, so no `# unsafe-ok`" outcome, and the brute-force memory limit. `README.md`: add the known-limit note ("whole index loaded into memory").

### Key signatures

```python
@dataclass(frozen=True)
class IndexMetadata:
    embedding_model: str
    dimension: int
    chunk_size: int
    chunk_overlap: int
    schema_version: int = SCHEMA_VERSION   # spec lists it as a field; a default keeps callers short

class ReadableStore(Protocol):
    @property
    def metadata(self) -> IndexMetadata: ...
    def query(self, vector: Sequence[float], top_k: int) -> list[SearchHit]: ...
    def count(self) -> int: ...

class VectorStore(ReadableStore, Protocol):
    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None: ...
    def save(self) -> None: ...

def create_store(index_dir: Path, metadata: IndexMetadata, *, replace: bool = False) -> VectorStore: ...
def open_store(index_dir: Path, expected: IndexMetadata) -> ReadableStore: ...
```

Existing types used: `Chunk(id, source, page, index, text)` and `SearchHit(chunk, score)` from `agentic_rag.models`; `RetrievalIndexError`, `IngestError` from `agentic_rag.errors`. `Settings` has `chunk_size` / `chunk_overlap` (defaults 1000 / 200); the CLI, not `store.py`, builds `expected`.

### Behaviour (from the spec)

- `query`: at most `top_k` hits, best first, score = cosine similarity; ties broken by chunk ID ascending; a zero query vector (or zero stored vector) scores `0.0`, never `NaN`; `top_k < 1` raises `ValueError`; wrong vector length raises `RetrievalIndexError("vector size does not match the index")`.
- `add`: `ValueError` for unequal counts, wrong vector length or non-finite values; `IngestError("duplicate chunk id")` for a duplicate ID (within the batch or against already-added chunks). Nothing is added if validation fails.
- `save()` writes the whole index in one SQLite transaction and is the only step that makes it openable. Reopening gives identical hits in identical order (store float32; rank on the same float32 values after reload, with a deterministic tie-break).
- `open_store` checks, in this order, and logs one `WARNING` per refusal (field name only, no path or value): missing folder; no index file or unreadable/corrupt file (`sqlite3.Error`, bad BLOB size, missing table); no chunks; `schema_version` unknown; embedding model; vector size; chunk settings. On success one `INFO` line (chunk count, model name).
- `create_store(replace=False)` on an existing index raises `RetrievalIndexError("the index already exists")`. `replace=True` deletes only names in `INDEX_FILE_NAMES`; any other file or folder raises `RetrievalIndexError("the index folder contains other files")` and deletes nothing (check first, delete after). No `shutil.rmtree`. A failed unlink raises `RetrievalIndexError` and leaves the old index in place.
- File names are constants only; nothing is built from chunk text, source or document content.

## Notes

### Errors

| Case | Exception | Surfaced to |
|---|---|---|
| Missing folder, no/unreadable/corrupt index, empty, model/dimension/chunk/schema mismatch, wrong query vector size, index exists, other files present, failed delete | `RetrievalIndexError` (messages exactly as in spec requirements 8, 9, 12) | The CLI at startup (spec 22) as a user message; `search_documents` (spec 12) as an error observation |
| Duplicate chunk ID in `add` | `IngestError("duplicate chunk id")` | The indexer (spec 10) |
| Bad arguments (`top_k < 1`, unequal counts, wrong vector length, non-finite) | `ValueError` | Programming error, not shown to the model |

Never chain raw `OSError` or `sqlite3.Error` text into the message (it can contain host paths): use `raise ... from None` or a fixed message, and log only the exception class name.

### Boundaries

- `store.py` imports `models` and `errors` only. It does **not** import `embeddings` or `config`.
- The agent side (`search_documents`, retrieval) is typed against `ReadableStore` only. `open_store` returns a `ReadableStore`; the concrete class is private (e.g. `_SqliteStore`) and an opened store must not expose `add` or `save` (open read-only, e.g. `sqlite3.connect("file:...?mode=ro", uri=True)`, or load into memory and close).
- `store.py` and `ingest/` are the only modules allowed to use `Path.unlink`, `Path.rename`, `Path.write_bytes`, `Path.write_text` or `open(..., "w")`.
- No `pickle.load(s)`, `marshal.load`, `eval`, `exec` or `yaml.load` anywhere in `store.py`; the SQLite + float32 BLOB format needs none, so no `# unsafe-ok` lines.
- Store rows as float32. Decode with `numpy.frombuffer(blob, dtype="<f4")`, check `len == dimension`, and treat a mismatch as "unreadable".
- Close the SQLite connection after `save()` and after `open_store` has loaded the matrix, so Windows can delete or replace the file.
- The whole index is loaded into memory (brute-force `M @ q`); accepted limit, noted in `README.md`.
- Logging: `logger = logging.getLogger(__name__)`, lazy `%s` args, never chunk text.
- Typing: `mypy --strict` clean, ruff line length 100. Add `numpy==2.2.6` to the imports only (it is already pinned in `requirements.txt`).
- `test_store.py` must not touch the real index; use the `index_dir` and `corpus` fixtures and `corpus.snapshot()` / `assert_unchanged` to prove the outside file and corpus are unchanged.

### Test scenarios (`tests/test_store.py`, offline, `FakeEmbedder` vectors)

Protocol tests (both implementations): ranking order (US-1: query "Q2 budget" puts the budget note first, scores descending); `top_k` cap; `top_k` larger than count; ties ordered by ID; zero query vector gives `0.0` scores and no `NaN`; wrong-size vector (`RetrievalIndexError` for the concrete store, matching behaviour in the fake); `top_k=0` raises `ValueError`; duplicate IDs (`IngestError`); unequal counts, wrong vector length and non-finite (`nan`, `inf`) vectors raise `ValueError` and add nothing.

Concrete store only:
- save then reopen returns the same ranking and scores;
- `open_store` errors: missing folder, empty folder, damaged file (random bytes), truncated file, empty index (zero chunks), different model (US-2), different dimension, different chunk size, different overlap, unknown `schema_version`; assert each message and that it contains no path;
- `WARNING` logged on each refusal and one `INFO` on success (via `caplog`); no chunk text in any record;
- rebuild with `replace=True` leaves only the new chunks (US-3);
- `replace=True` with an extra file or folder in `index_dir` raises and leaves that file and the old index untouched (US-4);
- `replace=False` on an existing index raises "the index already exists";
- `open_store` result has no `add` / `save` attribute that works (read side only);
- static scan of `store.py` source (AST) for forbidden calls: `pickle.load(s)`, `marshal.load`, `eval`, `exec`, `yaml.load`, `shutil.rmtree`;
- the outside sentinel file and corpus are unchanged after all operations.

### Definition of done

`.\.venv\Scripts\python.exe -m pytest -q`, `-m ruff check .`, `-m ruff format --check .` and `-m mypy src` all pass. Milestones from the spec: M1 protocols + in-memory fake (1.5 h), M2 concrete store (2.5 h), M3 metadata checks (2 h), M4 safe load/replace + static scan (1 h), M5 full tests (2 h).

### Open points to confirm at `start`

- `schema_version` gets a default of `SCHEMA_VERSION` in `IndexMetadata` (the spec lists it as a plain field). Easy to drop if you want callers to pass it explicitly.
- The set of owned file names is `index.db` and `index.db-journal`. WAL mode is not used, so no `-wal` / `-shm` files are expected.

## History

<!-- Newest first. Add an entry here when a feature is completed; older entries move to feature-history.md -->
- **embedding-client** (2026-12-21): Implemented `src/agentic_rag/embeddings.py` (`EmbeddingClient`, `FastEmbedClient`, `build_embedding_client`), `EMBEDDING_BATCH_SIZE` and `default_model_cache_dir()` in `src/agentic_rag/config.py`, and offline stub-model tests in `tests/test_embeddings.py`.
- **chunking** (2026-12-21): Implemented `src/agentic_rag/ingest/chunker.py` (`chunk_text`, `make_chunk_id`) for overlapping fixed-size character windowing with deterministic 32-char SHA-256 IDs and `tests/test_chunker.py`.
- **corpus-discovery-and-loaders** (2026-12-21): Implemented `src/agentic_rag/ingest/` (`discover.py` for containment-checked corpus discovery and `loaders.py` for text, Markdown, and PDF loading with `load_corpus`), `tests/helpers.py`, `tests/fixtures/encrypted.pdf`, `tests/test_discover.py`, and `tests/test_loaders.py`.
- **retrieval-stack-decision** (2026-12-21): Created `docs/retrieval-decisions.md` (verified M1–M4 comparison & decisions for `fastembed==0.9.1` / `BAAI/bge-small-en-v1.5`, stdlib `sqlite3` + `numpy==2.2.6`, `pypdf==7.4.2`), pinned `requirements.txt`, and updated `.env.example`.
- **text-cleaning-and-log-sanitization** (2026-12-21): Implemented `src/agentic_rag/tools/__init__.py`, `src/agentic_rag/tools/_text.py` (`clean_text`, `TRUNCATION_MARKER_TEMPLATE`), `src/agentic_rag/logtext.py` (`safe_log_text`, `DEFAULT_LOG_CHARS`), `tests/test_text.py`, and `tests/test_logtext.py`.
