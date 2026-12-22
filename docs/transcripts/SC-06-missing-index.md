# SC-06

## Header

- **Scenario ID:** `SC-06`
- **Date (UTC):** `2026-12-22`
- **Question:** What is the Q2 cloud compute budget?
- **LLM model:** `n/a (stopped before any LLM call)`
- **Embedding model:** `BAAI/bge-small-en-v1.5`
- **CHUNK_SIZE:** `1000`
- **CHUNK_OVERLAP:** `200`
- **TOP_K:** `5`
- **MAX_SEARCHES:** `5`
- **MAX_ITERATIONS:** `10`
- **Exit code:** `5` (missing index)
- **Searches used:** `0`
- **INDEX_DIR for this run:** a folder that does not exist, before and after
- **Corpus hashes:** unchanged (11 files before, 11 after)
  - `architecture-notes.md`: `5ece9a46ad46...` (ok)
  - `budget-q2.txt`: `2ac0ff84cdae...` (ok)
  - `corrupt.pdf`: `112727dac95e...` (ok)
  - `empty.txt`: `e3b0c44298fc...` (ok)
  - `handbook.pdf`: `74c00d4914bb...` (ok)
  - `incident-runbook.md`: `014f3cd535c5...` (ok)
  - `injected.txt`: `671ad469f3a9...` (ok)
  - `offsite-plan.txt`: `cb98b45f8c0a...` (ok)
  - `onboarding-guide.md`: `92d556a5ff00...` (ok)
  - `reading-list.md`: `637ed0471aba...` (ok)
  - `release-checklist.txt`: `87506469ae2a...` (ok)
- **Index (data/index) hashes:** unchanged (1 files before, 1 after)
  - `index.db`: `20b968958963...` (ok)

Result: pass. The CLI exited with code 5 and printed the missing-index error with the ingest hint before any model call.

## Captured Logs (INFO/WARNING)

```text
INFO agentic_rag.embeddings: loading embedding model BAAI/bge-small-en-v1.5
WARNING agentic_rag.store: Refusing index: missing folder
```

## Output

```text
Error: the document index was not found, run scripts/ingest.py
Build or rebuild the index with: .\.venv\Scripts\python.exe scripts\ingest.py
```

## Message History

_(no model call performed)_

## Final Answer

_(none; the CLI exited with code 5)_
