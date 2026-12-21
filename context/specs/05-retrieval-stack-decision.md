# 05. Retrieval Stack Decision

- **Roadmap source**: `spec-roadmap.md`, Sprint 2 > Task 2.1 (subtasks 2.1.1 to 2.1.4)
- **Branch**: `feature/retrieval-stack-decision`
- **Estimate**: 7 h
- **Status**: Not started

## 1. Overview

Settle the overview's first open questions before any ingestion code is written: which embedding model, which vector store, which PDF text extractor, and which documents form the corpus. The result is a written comparison, the user's recorded choices, pinned packages, and the first provisional values for chunk size, overlap and `TOP_K`.

Business value: these choices decide privacy (does document text leave the machine?), cost, install effort on Windows, and how safe the index files are to load. Making them on purpose, with the criteria written down, is the learning outcome, and it prevents building loaders, an embedder and a store around the wrong libraries.

Relation to the roadmap: first task of Sprint 2. Specs 06 to 10 cannot be finished without it, and spec 08 is blocked until the embedder is chosen.

## 2. Goals and Non-Goals

**Goals**
- A comparison of embedding options, vector stores and PDF extractors against named criteria.
- One recorded decision per choice, made by the user, with its consequences for the code and the tests.
- Corpus rules: which documents are used and how private ones are treated.
- Pinned packages that install cleanly on the user's machine.
- Provisional starting values for `CHUNK_SIZE`, `CHUNK_OVERLAP` and `TOP_K`.

**Non-goals**
- Writing the loaders, chunker, embedder or store (specs 06 to 09).
- Measuring retrieval quality or fixing the final chunking values (spec 25).
- Choosing the LLM provider (spec 15) or the relevance-check mechanism (spec 20).
- OCR for scanned PDFs (assumed out of scope, see section 10).

## 3. Functional Requirements

**Document**
1. A file `docs/retrieval-decisions.md` is created (the location is inferred; the roadmap names no file). Required headings: `Context`, `Embedding options`, `Vector store options`, `PDF extractor and corpus rules`, `Decision`, `Accepted risks`, `Consequences for the code and tests`, `Provisional retrieval defaults`. Specs 20 and 25 append `Relevance check` and `Measured results`.
2. Every claim about a library or service behavior (limits, formats, install requirements) is checked against its official documentation with `/research`, and the source, date and version are written next to it. Unverified claims are removed or marked unverified.

**Embedding options (subtask 2.1.1)**
3. The comparison covers at least one local model and one hosted API. Criteria, one row each: vector size; cost; works offline; whether document text leaves the machine (privacy); maximum input length compared with a chunk; batch and rate limits; Windows install effort (wheels, model download size, first-run download); speed on the sample corpus size; whether an API key is needed (this decides `EMBEDDING_API_KEY`); determinism across runs; license.
4. It ends with a recommendation and the reasons, in at most five sentences.

**Vector store options (subtask 2.1.2)**
5. The comparison covers Chroma, FAISS and a SQLite-based store (the examples in the overview). Criteria: persistence format and location (file or folder); how per-chunk metadata (source, page, chunk ID, text) is stored; the distance metric and which direction is "more similar"; the query API; how a full rebuild replaces an index; whether loading an index executes pickle or other untrusted code; wheels for the Python version in use on Windows 11; extra dependencies; embedded or server-based (embedded is preferred, `code-build.md` section 6); whether the embedding model name, vector size and chunking settings can be stored with the index (needed by spec 09).
6. It ends with a recommendation and the reasons, in at most five sentences.

**PDF extractor and corpus (subtask 2.1.3)**
7. The document compares at least two PDF text extractors. Criteria: text quality per page; detecting encrypted files; detecting pages with no text (scanned); behavior on corrupt files (the exception types raised); reading the page count before extracting; speed; pure Python or native code; memory use; license.
8. Corpus rules are written down: supported types are PDF, plain text and Markdown (inferred from "PDFs or notes"); development and tests use the throwaway documents in `data/corpus/` (spec 01) and temporary folders; real or private documents are indexed only with the user's explicit say-so; scanned PDFs with no extractable text are skipped with a warning and no OCR is attempted (inferred).

**Decision (subtask 2.1.4)**
9. The user's choice for each of embedder, vector store and PDF extractor is recorded in the `Decision` section, with the date, the reasons, and a "Revisit when" line (for example "if the corpus grows past what an embedded store handles").
10. **Assumed outcome for the rest of the specs**: an embedded, file-based vector store with no separate server process, and a PDF extractor that exposes per-page text, a page count and a way to detect encrypted files. No assumption is made about the embedder: whether it is local or hosted is the user's decision and blocks spec 08.
11. The `Accepted risks` section states what the chosen options do not cover (for example document text leaving the machine with a hosted embedder, a PDF parser run on untrusted files, an index file that someone with local access could replace).
12. The `Consequences for the code and tests` section states, for each choice, what changes if it is reversed later: the index must be rebuilt, and spec 09 detects the mismatch with `RetrievalIndexError`.
13. If the chosen embedder is hosted, the document states that document text is sent to the provider and that the README must say so (spec 28). If it is local, it states the model download and where the files live.

**Applying the decision**
14. `project-overview.md` (Stack and Open questions) and `project-structure.md` (section 6 and the module table where the store, embedder or extractor are named) are updated, and the matching open questions are changed to "Resolved" with a pointer to `docs/retrieval-decisions.md`.
15. The chosen packages are pinned with `==` in `requirements.txt` (type stubs in `requirements-dev.txt`, and a narrow `[[tool.mypy.overrides]]` in `pyproject.toml` for any untyped package). `.env.example` and `code-build.md` section 2 are updated, including whether `EMBEDDING_API_KEY` is needed. `pip install -r requirements.txt` succeeds in a clean venv and each package imports.
16. The `Provisional retrieval defaults` section proposes starting values for `DEFAULT_CHUNK_SIZE`, `DEFAULT_CHUNK_OVERLAP`, `DEFAULT_TOP_K` and `DEFAULT_MAX_CHUNK_CHARS` (and, if the user wants, `DEFAULT_MAX_SEARCHES`, `DEFAULT_MAX_INGEST_FILE_BYTES` and `DEFAULT_MAX_PDF_PAGES`), agreed with the user. They must satisfy: chunk size fits the embedder's maximum input; overlap is smaller than chunk size; `MAX_CHUNK_CHARS` does not exceed `MAX_OBSERVATION_CHARS`. They are marked provisional and applied in `config.py` and `.env.example`. Spec 25 fixes them by measurement.
17. No application code is written in this task except those config defaults.

## 4. Non-Functional Requirements

- **Clarity**: the document is readable in under 15 minutes and each claim names a criterion, not a feeling.
- **Traceability**: every later requirement that depends on a choice (spec 06 extractor behavior, spec 08 embedder, spec 09 store) can be traced to a row in the comparison tables.
- **Honesty**: threats and limits that the chosen option does not cover are stated as such.
- **Verifiability**: the pinned packages were installed and imported, not just read about.

## 5. User Stories

**US-1: Understand the trade-off**
- Given a reader new to the project
- When they open `docs/retrieval-decisions.md`
- Then they can say whether document text leaves the machine, what the index files are, and why each choice was made.

**US-2: Unblock implementation**
- Given the decisions are recorded
- When a developer starts specs 06 to 09
- Then no open question about the embedder, store or extractor remains and the packages install.

**US-3: Reverse a choice later**
- Given the user switches the embedding model
- When they read the `Consequences` section
- Then they know the index must be rebuilt and that the old index is refused, not silently misused.

## 6. Dependencies

- Spec 01 (environment, `docs/` and `requirements.txt` in place).
- Input: `context/project-overview.md` open questions 1 and 2 (roadmap open questions 1, 2, 3 and 13).
- External: official documentation of the compared libraries and services (checked with `/research`); PyPI access to verify installs.

## 7. Data Model and Key Entities

Not applicable. The artifact is a Markdown document plus edits to `requirements*.txt`, `.env.example`, `pyproject.toml`, `config.py` defaults and the context docs.

## 8. Interface Contracts

Required headings in `docs/retrieval-decisions.md`: `Context`, `Embedding options`, `Vector store options`, `PDF extractor and corpus rules`, `Decision`, `Accepted risks`, `Consequences for the code and tests`, `Provisional retrieval defaults`.

Each comparison table has one row per criterion and one column per option.

## 9. Edge Cases and Error Handling

- **A package does not install on the user's Python or Windows version**: it is marked as failed in the table with the error, and the next option is considered.
- **A claimed capability turns out to be missing** (for example no encrypted-file detection): the claim is removed or marked unverified, and the effect on spec 06 is noted.
- **The user wants more than one embedder**: out of scope here; one embedder is recorded, and a second would need a new spec.
- **The decision is later reversed**: the document records its date and a "Revisit when" line.
- **Provisional values prove wrong**: spec 25 replaces them and records the measurements; nothing else depends on the exact numbers.

## 10. Open Questions and Assumptions

- **Open (blocking spec 08)**: local or hosted embedder, and which model (roadmap open question 2). The sources name none. The trade-offs are privacy and offline use against quality, cost and setup.
- **Open (roadmap open question 1)**: which documents form the real corpus. Development uses the throwaway samples; the user decides when, and whether, real documents are indexed.
- **Assumption**: option "embedded, file-based store" is chosen (requirement 10). If the user prefers a server-based store, spec 09 and `code-build.md` section 6 change.
- **Assumption**: supported file types are PDF, plain text and Markdown only (inferred).
- **Assumption (roadmap open question 13)**: scanned PDFs are skipped and no OCR is used. Adding OCR would need a new spec.
- **Assumption**: provisional chunking values are character-based, as in spec 02.
- **Open**: whether `EMBEDDING_API_KEY` stays as a separate key. It depends on whether the embedder and the LLM share a provider (spec 02 requirement 10).

## 11. Milestones

1. **M1** (2 h): embedding comparison and recommendation (2.1.1).
2. **M2** (2 h): vector store comparison and recommendation (2.1.2).
3. **M3** (1.5 h): PDF extractor comparison and corpus rules (2.1.3).
4. **M4** (1.5 h): record the decisions, update the docs, pin and install packages, set provisional defaults (2.1.4).
