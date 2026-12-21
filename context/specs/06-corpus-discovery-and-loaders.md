# 06. Corpus Discovery and Loaders

- **Roadmap source**: `spec-roadmap.md`, Sprint 2 > Task 2.2 (subtasks 2.2.1 to 2.2.5)
- **Branch**: `feature/corpus-discovery-and-loaders`
- **Estimate**: 8.5 h
- **Status**: Not started

## 1. Overview

Find the documents to index and read their text. `ingest/discover.py` walks the corpus folder and returns only supported files that really live inside it. `ingest/loaders.py` turns each file into per-page text, and turns every problem file (empty, oversized, binary, encrypted, corrupt, scanned) into a clear `IngestError` so one bad document never stops the rest.

Business value: PDFs and notes are untrusted input from the outside world. A corpus escape, a crash on one corrupt file, or an unbounded read would break either safety or the whole ingest run.

Relation to the roadmap: second task of Sprint 2. Used by spec 10 (the indexer). It needs the extractor chosen in spec 05, and the sample documents from spec 01 and the fixtures from spec 03 for its tests.

## 2. Goals and Non-Goals

**Goals**
- Discover supported files deterministically, never leaving the corpus root and never following links.
- Load text and Markdown files and PDF files into per-page text, with size and page caps.
- Report each unusable file with a fixed reason and its corpus-relative path.

**Non-goals**
- Chunking (spec 07), cleaning (`clean_text`, applied by spec 10), embedding and indexing (specs 08 to 10).
- OCR for scanned PDFs (assumed out of scope, spec 05).
- Any write, rename or delete of a document. Loaders only read.

## 3. Functional Requirements

**Discovery (`ingest/discover.py`)**
1. `discover_files(corpus_root: Path) -> list[Path]` returns corpus-relative paths of supported files, sorted by `as_posix()` so the order is the same on every run. It imports only `errors`, `logtext` and the standard library.
2. Supported types are `.pdf`, `.txt` and `.md`, compared case-insensitively on the extension (constant `SUPPORTED_SUFFIXES`; inferred from "PDFs or notes"). Other files are ignored without error.
3. Files and folders whose name starts with `.` are skipped (inferred). The Windows "hidden" attribute is not checked (see section 10).
4. The corpus root is resolved once. If it does not exist or is not a directory, `IngestError("corpus folder not found")` is raised.
5. Every candidate path is resolved and must satisfy `resolved.is_relative_to(resolved_root)`. A string-prefix check is forbidden.
6. Links are never followed or indexed. An entry is treated as a link when its resolved path differs from its lexical path after `os.path.normcase` (this catches symlinks and Windows junctions). A link whose target is outside the corpus is skipped with a `WARNING`; a link whose target is inside is skipped with a `DEBUG` line. Directories are walked without following links.
7. A sibling folder whose name starts like the corpus folder (for example `corpus-evil` next to `corpus`) is never read.

**Loaders (`ingest/loaders.py`)**
8. `Page(number: int | None, text: str)`, `LoadedDocument(source: str, pages: tuple[Page, ...])` and `SkippedFile(source: str, reason: str)` are frozen dataclasses defined in `loaders.py` (inferred: they are used only by ingestion). `source` is the corpus-relative path with forward slashes.
9. `load_document(corpus_root: Path, relative_path: Path, settings: Settings) -> LoadedDocument` resolves the path again and requires it inside the corpus (defense in depth), otherwise `IngestError("path is outside the corpus")`.
10. Text and Markdown files: refuse a file larger than `settings.max_ingest_file_bytes` before reading it (`IngestError("file is too large")`); decode as UTF-8 (a leading byte order mark is dropped) with `errors="replace"`; refuse a binary file, meaning a NUL in the first 8,192 bytes or more than 30% U+FFFD after decoding (`IngestError("file is not text")`, inferred from project 03); refuse an empty or whitespace-only file (`IngestError("file is empty")`). The result is one page with `number=None`.
11. PDF files: refuse a file larger than `settings.max_ingest_file_bytes`; read the page count first and refuse more than `settings.max_pdf_pages` pages (`IngestError("too many pages")`, never silently truncated); extract text per page with the extractor chosen in spec 05, with 1-based `Page.number`; a page with no text is left out but numbering is kept.
12. PDF failures become `IngestError` with fixed wording: encrypted (`"pdf is encrypted"`), corrupt or unreadable (`"pdf could not be read"`), no page has extractable text, as for a scanned PDF (`"pdf has no extractable text"`). Extractor exceptions and `OSError` are caught at the narrowest points, and the cause is chained with `raise ... from exc`.
13. An `OSError` while reading any file (missing because it was deleted after discovery, permission denied) becomes `IngestError("file could not be read")`.
14. `IngestError` messages contain the corpus-relative path and fixed wording only: never an absolute host path, never raw extractor or `OSError` text.
15. `load_corpus(corpus_root: Path, files: Sequence[Path], settings: Settings) -> tuple[list[LoadedDocument], list[SkippedFile]]` loads each file, catches `IngestError` per file, and returns the skipped files with their reason. One bad file never stops the others. Each skip is logged at `WARNING` with the path passed through `safe_log_text`. Other exceptions are not caught.
16. Loaders do not clean or chunk text, and never execute anything found in a document.
17. Tests: `tests/test_discover.py` covers nested folders, unsupported types, hidden entries, upper-case extensions, deterministic order, a missing corpus, a link pointing outside (skipped with a clear reason where the OS or user rights do not allow creating one), a link pointing inside, and a sibling folder named like the corpus. `tests/test_loaders.py` covers normal text, Markdown, empty, whitespace-only, oversized, binary, bad UTF-8, a byte order mark, a valid multi-page PDF (page numbers), an encrypted PDF, a corrupt PDF, a scanned (no-text) PDF, a PDF over the page cap, a missing file, `load_corpus` with a mix of good and bad files, and error text with no absolute path. Every test uses the `corpus` fixture and `assert_unchanged` on the outside file and the corpus.

## 4. Non-Functional Requirements

- **Safety**: no path outside the corpus root is ever opened; no link is followed; no loader writes anything.
- **Boundedness**: a file is size-checked before it is read, and a PDF is page-checked before it is extracted, so one document cannot exhaust memory.
- **Privacy**: document text is never logged; only corpus-relative names (sanitized) are.
- **Robustness**: a bad file produces one `WARNING` and a skipped entry, never a crash of the run.
- **Determinism**: the same corpus gives the same file order and the same pages.
- **Typing**: `mypy --strict` passes.

## 5. User Stories

**US-1: Escape refused**
- Given a folder named `corpus-evil` beside `corpus`, and a link inside `corpus` pointing to it
- When discovery runs
- Then neither the link nor anything in `corpus-evil` is returned, and the outside files are unchanged.

**US-2: One bad file, the rest load**
- Given a corpus with a good note, an empty file and a corrupt PDF
- When `load_corpus` runs
- Then the note is loaded and two skipped entries name the files and the reasons.

**US-3: PDF pages**
- Given a three-page PDF
- When it is loaded
- Then the document has three pages numbered 1 to 3.

**US-4: Scanned PDF**
- Given a PDF whose pages contain no extractable text
- When it is loaded
- Then it is skipped with `pdf has no extractable text`.

## 6. Dependencies

- Spec 02 (`IngestError`, `Settings` limits), spec 03 (`corpus` fixture, `assert_unchanged`), spec 04 (`safe_log_text`), spec 05 (the PDF extractor, supported types).
- Libraries: the PDF extractor chosen in spec 05, standard library (`os`, `pathlib`).
- External: none.

## 7. Data Model and Key Entities

| Entity | Fields | Notes |
|---|---|---|
| `Page` | `number`, `text` | `number` is `None` for text and Markdown files |
| `LoadedDocument` | `source`, `pages` | `source` is the corpus-relative path |
| `SkippedFile` | `source`, `reason` | `reason` is the fixed wording of the `IngestError` |

Constants: `SUPPORTED_SUFFIXES`, `BINARY_SNIFF_BYTES = 8192`, `BINARY_REPLACEMENT_RATIO = 0.3`.

## 8. Interface Contracts

```python
def discover_files(corpus_root: Path) -> list[Path]: ...
def load_document(corpus_root: Path, relative_path: Path, settings: Settings) -> LoadedDocument: ...
def load_corpus(corpus_root: Path, files: Sequence[Path],
                settings: Settings) -> tuple[list[LoadedDocument], list[SkippedFile]]: ...
```

Raises `IngestError` only (`discover_files` for a missing corpus, `load_document` for a bad file). `load_corpus` raises nothing for a bad file.

## 9. Edge Cases and Error Handling

- **Check-then-use race**: a file can be replaced between discovery and loading. Loaders resolve the path again right before reading, and the remaining window is accepted for a single-user learning project.
- **Files with odd names**: control characters or newlines in a file name stay in `source`; they are sanitized only in logs and cleaned before being shown to the model (specs 12 and 13).
- **Case-insensitive file systems**: extensions are compared case-insensitively, and `is_relative_to` is applied to resolved paths.
- **Very long paths**: an `OSError` from `resolve()` skips that entry with a `WARNING`.
- **Encoding guesses**: a Windows-1252 text file decodes with replacement characters and is kept unless it trips the binary rule; accepted.
- **Hyphenation and layout in PDFs**: text is kept as the extractor returns it; repairing it is not this spec's job.
- **Duplicate documents**: two files with the same content are both loaded; deduplication is out of scope.
- **Parser exposure**: a PDF parser runs on untrusted files. The size and page caps limit the damage, and nothing from a document is executed.

## 10. Open Questions and Assumptions

- **Assumption**: `Page`, `LoadedDocument` and `SkippedFile` live in `loaders.py` rather than `models.py` because only ingestion uses them (inferred).
- **Assumption**: all links are skipped, even those pointing inside the corpus. The roadmap only requires refusing links that leave the corpus; skipping all is stricter and avoids duplicates and cycles. Confirm.
- **Assumption**: more than `max_pdf_pages` pages refuses the file instead of truncating it, so an answer never silently rests on a partial document (inferred).
- **Assumption**: the binary rule (NUL in the first 8,192 bytes, or more than 30% replacement characters) is reused from project 03 (inferred).
- **Note from spec 05** (extractor is `pypdf==7.4.2`, see `docs/retrieval-decisions.md`): `pypdf`'s own docs warn that broken PDFs may raise exceptions other than `PyPdfError`. Requirement 15 says other exceptions are not caught, so such an error would abort the whole ingest run, which `python-standards.md` forbids. Proposed: wrap only the `pypdf` calls (open, page count, per-page text) in one narrow `except Exception` that raises `IngestError("pdf could not be read")` with `from exc`, with a comment saying why, and add a test that makes a fake page raise a `KeyError`. Check `reader.is_encrypted` before reading the page count, because whether `pypdf` can give the page count of an encrypted file is unverified. Confirm when starting spec 06.
- **Open**: whether the Windows hidden file attribute should also skip files. Only dot-prefixed names are skipped now.
- **Open**: how the tests create encrypted and scanned PDFs without a PDF writer. Assumed: valid and scanned PDFs are built from hand-written bytes in `tests/helpers.py`, and an encrypted PDF is a small checked-in fixture; both depend on the extractor chosen in spec 05.
- **Open**: whether Markdown front matter or code fences should be stripped. Not stated in the sources; kept as text.

## 11. Milestones

1. **M1** (1.5 h): `discover_files` with types, hidden entries, order (2.2.1).
2. **M2** (1.5 h): containment and link handling (2.2.2).
3. **M3** (1.5 h): text and Markdown loader (2.2.3).
4. **M4** (2 h): PDF loader and its failure mapping (2.2.4).
5. **M5** (2 h): `tests/test_discover.py`, `tests/test_loaders.py` and `load_corpus` (2.2.5).
