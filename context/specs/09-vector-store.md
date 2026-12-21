# 09. Vector Store

- **Roadmap source**: `spec-roadmap.md`, Sprint 2 > Task 2.5 (subtasks 2.5.1 to 2.5.5)
- **Branch**: `feature/vector-store`
- **Estimate**: 9 h
- **Status**: Not started

## 1. Overview

Keep the chunks and their vectors, rank them by similarity to a query vector, and persist everything under `INDEX_DIR`. `store.py` also records which embedding model and chunking settings built the index, and refuses an index that is missing, empty, unreadable or built with different settings.

Business value: this is the memory of the whole system. If the index silently mixes vectors from two models, every answer is wrong in a way nobody sees. Recording the settings and refusing a mismatch turns that silent failure into a clear `RetrievalIndexError`. Loading only files this project wrote keeps the index from becoming a code execution path.

Relation to the roadmap: fifth task of Sprint 2. Written to by spec 10 (the indexer); read by spec 12 (retrieval) and checked at startup by spec 22 (CLI). It needs the store chosen in spec 05.

## 2. Goals and Non-Goals

**Goals**
- A write-side protocol for ingestion and a separate read-only protocol for the agent side.
- A concrete store that persists to `INDEX_DIR` and loads back with the same ranking.
- A recorded, checked description of how the index was built.
- Safe loading and safe replacement of index files.

**Non-goals**
- The store choice (spec 05), embedding (spec 08), chunking (spec 07).
- Query embedding, relevance thresholds, formatting hits (spec 12).
- Incremental updates or deleting single documents (full rebuild only, assumed).
- Concurrent writers or readers while a rebuild runs.

## 3. Functional Requirements

**Protocols (subtask 2.5.1)**
1. `store.py` defines `IndexMetadata` (frozen dataclass: `embedding_model: str`, `dimension: int`, `chunk_size: int`, `chunk_overlap: int`, `schema_version: int`) and two protocols. `ReadableStore` has `query(vector: Sequence[float], top_k: int) -> list[SearchHit]`, `count() -> int` and a read-only `metadata: IndexMetadata`. `VectorStore(ReadableStore)` adds `add(chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None` and `save() -> None`. The search tool and retrieval code are typed against `ReadableStore` only, so the agent side has no write method (inferred, from the least-privilege rule).
2. `query` returns at most `top_k` hits, best first, as `SearchHit(chunk, score)`. The score is the cosine similarity (inferred), where a higher value means more similar (spec 03). Ties are broken by chunk ID ascending so the order is deterministic. A zero query vector gives a score of `0.0` for every chunk, never `NaN`. `top_k` must be at least 1, otherwise `ValueError`.
3. `add` requires equal numbers of chunks and vectors, every vector of length `metadata.dimension` and finite, and chunk IDs unique within the index; otherwise `ValueError`, or `IngestError("duplicate chunk id")` for a duplicate. Chunk text and metadata are stored with the vector so a hit can be returned without reading the corpus.
4. A minimal in-memory implementation, `InMemoryVectorStore`, lives in `tests/fakes.py` and passes the same protocol tests as the concrete store (they are written once and run against both).

**Concrete store (subtask 2.5.2)**
5. The concrete store chosen in spec 05 implements `VectorStore`. `create_store(index_dir: Path, metadata: IndexMetadata, *, replace: bool = False) -> VectorStore` makes an empty writable index; `open_store(index_dir: Path, expected: IndexMetadata) -> ReadableStore` opens an existing index read-only.
6. `save()` writes the vectors, the chunk records and the metadata to files inside `index_dir`. A store that is opened again returns the same hits in the same order for the same query.
7. File names inside `index_dir` are fixed constants. No file name, path or folder is ever built from chunk text, a source name or any document content.

**Recorded settings and mismatch checks (subtask 2.5.3)**
8. The metadata is stored with the index. `open_store` compares the stored metadata with `expected` field by field and raises `RetrievalIndexError` for: a missing folder (`"the document index was not found, run scripts/ingest.py"`); a folder with no index files or unreadable or corrupt index files (`"the document index is unreadable"`); an index with no chunks (`"the document index is empty"`); a different embedding model (`"the index was built with a different embedding model"`); a different vector size (`"the index was built with a different vector size"`); different chunk settings (`"the index was built with different chunk settings"`); an unknown `schema_version` (`"the index format is not supported"`). Messages name the field, never a path or value.
9. `query` rejects a vector whose length is not `metadata.dimension` with `RetrievalIndexError("vector size does not match the index")`.
10. The caller (the CLI, spec 22) builds `expected` from `Settings` and the embedder's `model_name` and `dimension`. `store.py` does not import `embeddings`.

**Safe persistence (subtask 2.5.4)**
11. The store loads only files this project wrote, from fixed names inside `index_dir`. Loading never calls `pickle.load`, `pickle.loads`, `marshal.load`, `eval`, `exec` or `yaml.load`. If the chosen backend needs one of them for its own file format, that line carries `# unsafe-ok: <reason>`, the file is read only from `index_dir`, and the reason is recorded in `docs/retrieval-decisions.md`.
12. `create_store(..., replace=True)` removes an existing index first, but only files whose names are in the store's own fixed list. If `index_dir` contains any other file or folder, it raises `RetrievalIndexError("the index folder contains other files")` and deletes nothing. With `replace=False` an existing index raises `RetrievalIndexError("the index already exists")`. No recursive delete of the folder is used.
13. `store.py` is the only module, together with `ingest/`, that may use `Path.unlink`, `Path.rename`, `Path.write_bytes`, `Path.write_text` or `open(..., "w")`.

**Logging and tests (subtask 2.5.5)**
14. `open_store` logs one `INFO` line (chunk count, embedding model name) and one `WARNING` per refusal. No chunk text is logged.
15. `tests/test_store.py` runs the protocol tests against `InMemoryVectorStore` and the concrete store, using `FakeEmbedder` vectors, and covers: ranking order; the `top_k` cap and `top_k` larger than the count; ties; a zero query vector; a wrong-size vector; an empty index; duplicate IDs; non-finite vectors; save and reopen giving the same ranking; every `RetrievalIndexError` case in requirement 8 (including a damaged index file); a rebuild with `replace=True` that leaves only the new data; `replace=True` refused when other files are present (and nothing deleted); `replace=False` refused on an existing index; the static scan for forbidden calls in `store.py` (requirement 11); and that the outside file and corpus stay unchanged.

## 4. Non-Functional Requirements

- **Safety**: loading an index cannot run code from the file; replacing an index cannot delete anything that is not an index file.
- **Least privilege**: the type used by the agent side has no method that writes.
- **Determinism**: the same query on the same index returns the same hits in the same order.
- **Honesty**: a mismatched index is refused with a clear message, never used.
- **Privacy**: index files contain chunk text. They live under the git-ignored `data/` folder.
- **Typing**: `mypy --strict` passes; both implementations are checked against the protocols.

## 5. User Stories

**US-1: Rank by similarity**
- Given an index of the sample notes built with `FakeEmbedder`
- When a test queries with the vector for "Q2 budget"
- Then the budget note is the first hit and the scores are in descending order.

**US-2: Wrong embedder refused**
- Given an index built with one embedding model
- When it is opened with an expected model name that differs
- Then `RetrievalIndexError("the index was built with a different embedding model")` is raised.

**US-3: Rebuild replaces the old index**
- Given an existing index and a new build with `replace=True` and different documents
- When the new index is saved and reopened
- Then only the new chunks are present.

**US-4: Unknown files protected**
- Given an `index_dir` that also holds a file this project did not write
- When `create_store(..., replace=True)` is called
- Then it raises `RetrievalIndexError` and the unknown file is untouched.

## 6. Dependencies

- Spec 02 (`RetrievalIndexError`, `IngestError`, `Settings`), spec 03 (`Chunk`, `SearchHit`, `FakeEmbedder`, `corpus` and `index_dir` fixtures, `assert_unchanged`), spec 05 (the store decision and package).
- Libraries: the vector store package chosen in spec 05, standard library.

## 7. Data Model and Key Entities

| Entity | Fields | Notes |
|---|---|---|
| `IndexMetadata` | `embedding_model`, `dimension`, `chunk_size`, `chunk_overlap`, `schema_version` | describes how the index was built |
| index record | chunk `id`, `source`, `page`, `index`, `text`, vector | one per chunk |
| `ReadableStore`, `VectorStore` | see requirement 1 | read side and write side |

Constants: `SCHEMA_VERSION`, the fixed index file names.

## 8. Interface Contracts

```python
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

Raises `RetrievalIndexError`, `IngestError` (duplicate ID) and `ValueError` (bad arguments).

## 9. Edge Cases and Error Handling

- **A half-written index**: `save()` is the only step that makes an index openable, and the indexer writes to a temporary folder first (spec 10), so a crash leaves the previous index usable.
- **An index file edited or replaced by someone with local access**: outside the threat model; loading only reads fixed names and never runs code from them, which limits the damage to wrong or missing results.
- **A very large index**: the whole index may be loaded into memory by some backends; accepted for a learning project, and noted in `README.md` as a known limit.
- **Vectors with different norms**: cosine similarity does not depend on length; a zero vector scores `0.0`.
- **Case-insensitive file systems**: fixed file names are compared as written; no name differs only by case.
- **Antivirus locks on Windows**: a failed delete or rename during `replace=True` raises `RetrievalIndexError` and leaves the old index in place.
- **Chunk text containing control characters**: stored as given (it was cleaned by spec 10); the store never logs it.

## 10. Open Questions and Assumptions

- **Assumption**: the metric is cosine similarity and a higher score means more similar (spec 03). If the chosen backend only offers another metric, vectors are normalised or scores are converted so the direction holds.
- **Assumption**: a read-only `ReadableStore` is split from `VectorStore` (requirement 1). The structure file describes one `VectorStore`; the split makes "the agent cannot write" visible in the types.
- **Assumption**: the index is rebuilt in full; there is no add-or-update of single documents (roadmap open question 14).
- **Assumption**: `schema_version` starts at 1 and changes only when the file format changes.
- **Open**: how the chosen backend stores the metadata (a side file or the backend's own metadata). Spec 05 decides the backend; the behavior in requirement 8 does not change.
- **Open**: whether the relevance score threshold (roadmap open question 12) belongs in `query` or in retrieval. Assumed retrieval (spec 12); the store returns raw ranked hits.

## 11. Milestones

1. **M1** (1.5 h): `IndexMetadata`, `ReadableStore`, `VectorStore`, in-memory store and protocol tests (2.5.1).
2. **M2** (2.5 h): the concrete store with save, open and ranking (2.5.2).
3. **M3** (2 h): recorded settings and the `RetrievalIndexError` cases (2.5.3).
4. **M4** (1 h): safe loading, safe replacement and the static scan (2.5.4).
5. **M5** (2 h): `tests/test_store.py` complete (2.5.5).
