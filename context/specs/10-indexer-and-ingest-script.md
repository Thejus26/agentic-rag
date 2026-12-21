# 10. Indexer and Ingest Script

- **Roadmap source**: `spec-roadmap.md`, Sprint 2 > Task 2.6 (subtasks 2.6.1 to 2.6.5)
- **Branch**: `feature/indexer-and-ingest-script`
- **Estimate**: 9.5 h
- **Status**: Not started

## 1. Overview

Join the pieces of Sprint 2 into one deliberate step: discover documents, load them, chunk and clean the text, embed it, and write a new index. `ingest/indexer.py` does the work and returns an `IngestReport`; `scripts/ingest.py` runs it from the command line and prints a summary. A failed run never leaves a half-written index that looks valid.

Business value: this is the "ingestion pipeline" deliverable, and it is the only code that writes the index. Keeping it a separate script (not a tool) is what keeps the agent read-only. Reporting what was skipped, and why, is how a user finds out that a PDF was scanned or a note was empty.

Relation to the roadmap: last task of Sprint 2. Needs specs 04 and 06 to 09. Spec 13 (the search tool) and spec 22 (the CLI) rely on the index it writes; spec 25 rebuilds it while tuning.

## 2. Goals and Non-Goals

**Goals**
- A full rebuild of the index from the corpus, reported file by file.
- Bad documents skipped with a reason; embedding failures abort without damaging the previous index.
- A command-line script with a clear summary and exit codes.
- The same corpus always gives the same index contents.

**Non-goals**
- Incremental updates, watching the corpus for changes, or deleting single documents (full rebuild only, assumed).
- Any retrieval or search (spec 12).
- Letting the agent start an ingest. The agent has no such tool.
- Tuning the chunking values (spec 25).

## 3. Functional Requirements

**Indexer (subtask 2.6.1)**
1. `ingest/__init__.py` exposes `ingest_corpus(settings: Settings, embedder: EmbeddingClient) -> IngestReport`. The embedder is passed in so tests can use `FakeEmbedder`; the script builds the real one.
2. The pipeline per run: `discover_files` and `load_corpus` (spec 06); for each loaded document, `chunk_text` per page (spec 07) with `start_index` continuing across pages; clean each chunk's text with `clean_text` (spec 04) using `max_chars=settings.chunk_size`, which never truncates because chunks are at most that long; drop any chunk whose cleaned text is empty; embed the cleaned texts through `embedder.embed` (which batches); and add the chunks and vectors to the store. Documents are processed one at a time so memory stays bounded.
3. The index is created with `IndexMetadata(embedding_model=embedder.model_name, dimension=embedder.dimension, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap, schema_version=SCHEMA_VERSION)`.
4. `IngestReport` is a frozen dataclass: `files_indexed: tuple[str, ...]` (corpus-relative paths), `files_skipped: tuple[SkippedFile, ...]` (spec 06), `chunk_count: int`, `embedding_model: str`.
5. If no chunk is produced at all (empty corpus, or every file skipped), `ingest_corpus` raises `IngestError("no documents could be indexed")` and changes nothing on disk (inferred).

**Failure handling and safe replacement (subtask 2.6.2)**
6. A file that cannot be loaded is skipped, logged at `WARNING` with its corpus-relative path (through `safe_log_text`) and listed in the report. The run continues.
7. An `EmbeddingError` aborts the run. Any other unexpected exception also aborts. In both cases the temporary index is removed and the error propagates.
8. The new index is built in a temporary folder next to `INDEX_DIR`, on the same drive (named `<index folder name>.building`, inferred). The previous index is not touched until the new one has been saved. Then the swap is rename-based: the old index folder is moved aside, the new one is renamed to `INDEX_DIR`, and the old one is removed with the store's safe delete (spec 09). If any step fails, the old index is restored and `IngestError("could not replace the index")` is raised.
9. A leftover temporary folder from an earlier crashed run is removed at the start of the next run, but only if it holds nothing except index files. Otherwise `IngestError("temporary index folder contains other files")` is raised and nothing is deleted.
10. `INDEX_DIR` never overlaps the corpus (spec 02), and ingestion never writes, renames or deletes anything inside the corpus.

**Script (subtask 2.6.3)**
11. `scripts/ingest.py` has a `main(argv: Sequence[str] | None = None) -> int`. It loads settings with `load_settings()`, builds the embedder with `build_embedding_client`, configures logging once (to `stderr`, `-v` for `INFO`, `-vv` for `DEBUG`), calls `ingest_corpus`, and prints a summary: number of files indexed, number of chunks, and each skipped file with its reason. The script may print; library code may not.
12. The summary names files by corpus-relative path only, passed through `safe_log_text`. It never prints a key, a header or document text.
13. Exit codes: `0` when the index was written (even if some files were skipped); `1` for `IngestError`, `EmbeddingError` or `RetrievalIndexError`; `3` for `ConfigError`; `130` when interrupted. A one-line message is printed and no traceback is shown.
14. Running the script twice on the same corpus gives an index with the same chunks, the same chunk IDs and the same metadata. The second run replaces the first.

**Logging**
15. `INFO` one line per file indexed (corpus-relative path, chunk count) and one summary line; `WARNING` per skipped file and for a retry; never any document text.

**Tests (subtasks 2.6.4 and 2.6.3)**
16. `tests/test_indexer.py` uses `FakeEmbedder` and a temporary corpus holding good, empty, corrupt and encrypted files, and covers: the expected chunk count; metadata recorded in the index; bad files in the report and not in the index; cleaned text (a zero-width character removed) and injected-instruction text indexed as ordinary text; chunk IDs unique across documents and pages; no chunk with empty text; embedding called in batches; an `EmbeddingError` mid-run leaving the previous index loadable and no temporary folder behind; a second run replacing the first; a leftover temporary folder handled; a temporary folder with other files refused; an empty or all-skipped corpus raising `IngestError`; and that the corpus and the outside file are unchanged.
17. `tests/test_ingest_script.py` (file name inferred) calls `main` with a monkeypatched embedder builder and `tmp_path` settings, and covers: the printed summary, the exit codes `0`, `1` and `3`, running twice giving identical index contents, and that no secret or document text appears in the output.

**Live check (subtask 2.6.5)**
18. With the real embedder, an opt-in run of `scripts/ingest.py` on `data/corpus/` (spec 01) indexes `budget-q2.txt`, `offsite-plan.txt`, `reading-list.md`, `handbook.pdf` and `injected.txt` (five files), and skips `empty.txt` (empty) and `corrupt.pdf` (unreadable) (two files). The index appears under `data/index/` and the counts are noted in `docs/retrieval-decisions.md`.

## 4. Non-Functional Requirements

- **Safety**: the corpus is only read; the only deletions are of index files, through the store's safe delete; nothing outside `INDEX_DIR` and its temporary sibling is written.
- **Atomicity**: the previous index stays usable until the new one is complete and swapped in.
- **Robustness**: one bad document costs one warning, not the run.
- **Privacy**: document text is never logged or printed. With a hosted embedder it is sent to the provider (spec 28).
- **Determinism**: the same corpus and embedder give the same chunks and IDs.
- **Boundedness**: documents are processed one at a time, and file size, page count and batch size are capped upstream.
- **Typing**: `mypy --strict` passes.

## 5. User Stories

**US-1: Build the index**
- Given the sample corpus and a configured embedder
- When the developer runs `scripts/ingest.py`
- Then an index is written and the summary lists five indexed files and two skipped ones with reasons.

**US-2: Failed run keeps the old index**
- Given an existing index and an embedding service that fails halfway
- When the script runs
- Then it exits with `1`, and the previous index still opens and answers queries.

**US-3: Rebuild replaces**
- Given a corpus that gained a new note
- When the script runs again
- Then the new index contains the new note and no leftover chunks from before.

**US-4: Nothing to index**
- Given a corpus where every file is empty or corrupt
- When the script runs
- Then it reports `no documents could be indexed` and the existing index is unchanged.

## 6. Dependencies

- Specs 04 (`clean_text`, `safe_log_text`), 06 (discovery and loaders), 07 (chunking), 08 (`EmbeddingClient`, `build_embedding_client`), 09 (`create_store`, safe delete, `IndexMetadata`). Spec 02 (`Settings`, errors) and spec 03 (fakes, fixtures). Spec 05 for the live run.
- Libraries: standard library; the embedder and store packages through specs 08 and 09.
- External: the real embedder, for the live check only.

## 7. Data Model and Key Entities

| Entity | Fields | Notes |
|---|---|---|
| `IngestReport` | `files_indexed`, `files_skipped`, `chunk_count`, `embedding_model` | result of one run |
| `SkippedFile` | `source`, `reason` | from spec 06 |

Constants: the temporary folder suffix `.building`.

## 8. Interface Contracts

```python
def ingest_corpus(settings: Settings, embedder: EmbeddingClient) -> IngestReport: ...
def main(argv: Sequence[str] | None = None) -> int: ...      # scripts/ingest.py
```

| Command | Result |
|---|---|
| `.\.venv\Scripts\python.exe scripts\ingest.py` | exit `0`, summary printed, index at `INDEX_DIR` |
| `.\.venv\Scripts\python.exe scripts\ingest.py -v` | the same, with one `INFO` line per file on `stderr` |

Raises (from `ingest_corpus`): `IngestError`, `EmbeddingError`, `RetrievalIndexError`.

## 9. Edge Cases and Error Handling

- **A file deleted after discovery**: skipped with `file could not be read` (spec 06).
- **Two documents with the same content**: both are indexed; their IDs differ because the source is part of the ID.
- **The embedding service is slow or rate limited**: handled by the embedder's retries (spec 08); a final failure aborts the run.
- **Interrupted run (`Ctrl+C`)**: the temporary folder is removed in a `finally` block where possible; any leftover is cleaned at the next run (requirement 9). Exit code `130`.
- **A crash between the two renames of the swap**: the old index sits aside under a known name; the next run reports it and restores or removes it only if it holds nothing but index files.
- **A very large corpus**: memory stays bounded per document, but the run can take long and cost money with a hosted embedder; the summary reports chunk counts so the user can see the size.
- **A corpus that changes while ingesting**: not supported; the result reflects whatever was readable.
- **Antivirus locks on Windows** during rename: the swap fails cleanly and the old index stays.

## 10. Open Questions and Assumptions

- **Assumption (roadmap open question 14)**: every run is a full rebuild that replaces the old index.
- **Assumption**: the build-then-swap design and the temporary folder name are inferred; the roadmap only says "the previous index stays usable".
- **Assumption**: an all-skipped or empty corpus is an error, not an empty index (requirement 5).
- **Assumption**: the script exit codes follow the CLI codes in `code-build.md` section 3 (`0`, `1`, `3`, `130`); code `2` (usage) is added if the script gains arguments beyond verbosity.
- **Assumption**: the five-and-two result in requirement 18 follows from the sample corpus in spec 01. If the sample documents change, update it.
- **Open**: whether the script should print the absolute index path. Only corpus-relative names are printed now, since the script's output may be pasted into transcripts.
- **Open**: a dry-run mode (discover and load without embedding) would help check a real corpus without sending text to a provider. Not in the sources; not added.

## 11. Milestones

1. **M1** (2.5 h): `ingest_corpus`, cleaning, chunking, embedding, `IngestReport` (2.6.1).
2. **M2** (2 h): per-file skips, abort handling, build-then-swap, leftover cleanup (2.6.2).
3. **M3** (2 h): `scripts/ingest.py`, summary, exit codes, `tests/test_ingest_script.py` (2.6.3).
4. **M4** (2 h): `tests/test_indexer.py` (2.6.4).
5. **M5** (1 h): live ingest of the sample corpus and recorded counts (2.6.5).
