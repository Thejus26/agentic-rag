# 07. Chunking

- **Roadmap source**: `spec-roadmap.md`, Sprint 2 > Task 2.3 (subtasks 2.3.1 to 2.3.3)
- **Branch**: `feature/chunking`
- **Estimate**: 5 h
- **Status**: Not started

## 1. Overview

Split the text of one page (or one text file) into overlapping chunks of a fixed size, and give every chunk its source, its page and a stable, unique ID. `ingest/chunker.py` is a small pure function: text in, `Chunk` objects out.

Business value: retrieval works on chunks, not whole documents. Chunks that are too big hide the answer in noise, too small lose context, and unstable IDs make an index impossible to compare or rebuild. Overlap keeps a sentence from being cut off from its context.

Relation to the roadmap: third task of Sprint 2. Used by spec 10 (the indexer), which loops over the pages from spec 06 and cleans each chunk. The chunk size and overlap values come from specs 02 and 05 and are tuned in spec 25.

## 2. Goals and Non-Goals

**Goals**
- Exact, predictable chunk boundaries and overlap.
- Every chunk carries its source, page, position and a stable unique ID.
- No empty chunks.

**Non-goals**
- Reading files (spec 06) or cleaning text (spec 04, applied by spec 10).
- Embedding or storing chunks (specs 08 and 09).
- Splitting on sentences, paragraphs or headings. Boundary-aware splitting is an open improvement (section 10).
- Choosing the chunk size and overlap values (specs 05 and 25).

## 3. Functional Requirements

1. `chunk_text(text: str, *, source: str, page: int | None, chunk_size: int, overlap: int, start_index: int = 0) -> list[Chunk]` lives in `src/agentic_rag/ingest/chunker.py`, which imports only `models` and the standard library. It takes primitives, not a loaded document, so it does not depend on spec 06.
2. `chunk_size` must be at least 1, `overlap` at least 0 and smaller than `chunk_size`, and `start_index` at least 0; otherwise `ValueError`. (`load_settings` already enforces the overlap rule, spec 02; the function checks it again.)
3. Sizes are measured in characters (inferred, as in spec 02).
4. Windows: the first window covers characters `0` to `chunk_size`, and each next window starts `chunk_size - overlap` characters after the previous one. The last window may be shorter. Text no longer than `chunk_size` gives one window. Windows are computed on the text exactly as given.
5. Each chunk's `text` is its window with leading and trailing whitespace removed. A window whose stripped text is empty produces no chunk. Nothing else is changed in the text.
6. `Chunk.index` is the 0-based position of the chunk, counting from `start_index`, so a caller that chunks several pages of one document can continue the numbering across pages.
7. `make_chunk_id(source: str, page: int | None, index: int) -> str` returns a lowercase hexadecimal SHA-256 digest of `source`, `page` and `index` joined with an unambiguous separator, truncated to 32 characters (inferred). It does not use Python's per-process `hash()`. The same input gives the same ID on every run and machine.
8. Chunks from different documents, different pages or different positions never share an ID in practice: this is tested over thousands of generated combinations.
9. Every returned `Chunk` has `source` and `page` copied from the arguments and satisfies the validation in spec 03 (relative `source`, `page` of 1 or more, non-empty `text`). Invalid `source` or `page` values raise `ValueError` from `Chunk`.
10. The function is pure: no I/O, no logging of text, no global state, and it never modifies its input.
11. The running time grows linearly with the length of the text, including text with no spaces or line breaks.
12. `tests/test_chunker.py` covers: exact boundaries and overlap for several sizes (for example size 10, overlap 3); overlap 0; text shorter than the size; text exactly `chunk_size` long; one character longer; text shorter than the overlap; the last short window; whitespace-only text and a page of only newlines (no chunks); leading and trailing whitespace stripped; very long text with no spaces; non-ASCII text and emoji (windows never split a code point); `start_index` continuing the numbering; the ID rules (same input same ID, different source, page or index different ID, `page=None` versus a page number, thousands of IDs unique); the `ValueError` cases; and that the input string is unchanged.

## 4. Non-Functional Requirements

- **Determinism**: the same input always gives the same chunks and IDs.
- **Safety**: the function touches no file and cannot be made to reach one by its input.
- **Boundedness**: output size is at most `ceil(len(text) / (chunk_size - overlap))` chunks.
- **Typing**: `mypy --strict` passes.

## 5. User Stories

**US-1: Overlapping windows**
- Given text of 25 characters, `chunk_size=10` and `overlap=3`
- When `chunk_text` runs
- Then the chunks start at characters 0, 7, 14 and 21 and each (except the last) is 10 characters.

**US-2: Stable IDs**
- Given the same page chunked twice
- When the IDs are compared
- Then they are identical, and they differ from the IDs of the same text in another document.

**US-3: No empty chunks**
- Given a page that contains only spaces and newlines
- When it is chunked
- Then the result is an empty list.

## 6. Dependencies

- Spec 03 (`Chunk`). Spec 04 (the chunker expects cleaned text from the indexer; it does not import the helper). Spec 05 (provisional chunk size and overlap, and the unit).
- Libraries: standard library (`hashlib`).

## 7. Data Model and Key Entities

Uses `Chunk(id, source, page, index, text)` from spec 03. No state.

## 8. Interface Contracts

```python
def chunk_text(text: str, *, source: str, page: int | None,
               chunk_size: int, overlap: int, start_index: int = 0) -> list[Chunk]: ...
def make_chunk_id(source: str, page: int | None, index: int) -> str: ...
```

Raises `ValueError` for invalid sizes or arguments. Raises nothing for any text.

## 9. Edge Cases and Error Handling

- **Combining characters** at a window edge may be separated from their base character; accepted.
- **A word cut in half** at a window edge is expected with fixed windows; the overlap reduces its effect.
- **Window of only whitespace** in the middle of a long text produces no chunk but still advances the numbering of later windows, so `index` follows window position, not the count of kept chunks (inferred; keeps IDs stable if whitespace changes elsewhere).
- **Same text on two pages** gives different IDs because the page is part of the ID.
- **Page `None`** (text and Markdown files) is a valid, distinct input to the ID.
- **Huge pages**: bounded by `max_ingest_file_bytes` and `max_pdf_pages` upstream (spec 06), not here.

## 10. Open Questions and Assumptions

- **Assumption**: fixed character windows are used. Spec 04 keeps paragraph breaks so a boundary-aware splitter could use them later. Whether to prefer breaking at whitespace or paragraph breaks is decided by measurement in spec 25 (roadmap open question 3).
- **Assumption**: IDs are 32 hexadecimal characters of a SHA-256 digest (128 bits). Any length that makes collisions negligible would do.
- **Assumption**: `index` follows window position (section 9). The alternative, numbering only kept chunks, would make IDs depend on whitespace elsewhere in the page.
- **Open**: whether chunk size should be counted in tokens rather than characters. Not needed by the sources; revisit with the embedder's input limit (spec 05).

## 11. Milestones

1. **M1** (2 h): `chunk_text` windows, overlap and argument validation (2.3.1).
2. **M2** (1.5 h): source, page, stable IDs and no empty chunks (2.3.2).
3. **M3** (1.5 h): `tests/test_chunker.py` (2.3.3).
