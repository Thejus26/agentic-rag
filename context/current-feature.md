# Current Feature: corpus-discovery-and-loaders

## Status

In Progress

## Goals

Spec: `context/specs/06-corpus-discovery-and-loaders.md` (roadmap Sprint 2 > Task 2.2, subtasks 2.2.1 to 2.2.5). Branch: `feature/corpus-discovery-and-loaders`. Estimate 8.5 h.

Find the documents to index and read their text. One bad file never stops the run.

### Deliverables

1. `src/agentic_rag/ingest/__init__.py` (new package, docstring only).
2. `src/agentic_rag/ingest/discover.py`: `SUPPORTED_SUFFIXES`, `discover_files`.
3. `src/agentic_rag/ingest/loaders.py`: `Page`, `LoadedDocument`, `SkippedFile`, `BINARY_SNIFF_BYTES = 8192`, `BINARY_REPLACEMENT_RATIO = 0.3`, `load_document`, `load_corpus`.
4. `tests/helpers.py`: hand-written byte builders for a valid multi-page PDF and a scanned (no-text) PDF (spec section 10, "Open").
5. A small checked-in encrypted PDF fixture (path to decide at start; depends on `pypdf==7.4.2`).
6. `tests/test_discover.py` and `tests/test_loaders.py`.

### Key Signatures

```python
# discover.py (imports only errors, logtext and stdlib)
SUPPORTED_SUFFIXES: frozenset[str]  # {".pdf", ".txt", ".md"}, compared on suffix.lower()
def discover_files(corpus_root: Path) -> list[Path]: ...  # corpus-relative, sorted by as_posix()

# loaders.py
@dataclass(frozen=True) class Page: number: int | None; text: str
@dataclass(frozen=True) class LoadedDocument: source: str; pages: tuple[Page, ...]
@dataclass(frozen=True) class SkippedFile: source: str; reason: str
def load_document(corpus_root: Path, relative_path: Path, settings: Settings) -> LoadedDocument: ...
def load_corpus(corpus_root: Path, files: Sequence[Path],
                settings: Settings) -> tuple[list[LoadedDocument], list[SkippedFile]]: ...
```

Existing code to use (verified):
- `agentic_rag.errors.IngestError(RagError)`.
- `agentic_rag.logtext.safe_log_text(value: object, max_chars: int = 80) -> str`.
- `agentic_rag.config.Settings` fields `max_ingest_file_bytes` (default 10 MiB) and `max_pdf_pages` (default 200).
- `pypdf==7.4.2` is pinned in `requirements.txt` (decision in `docs/retrieval-decisions.md`).

### Behavior (from the spec)

- **Discovery**
  - Types are `.pdf`, `.txt`, `.md`, compared case-insensitively. Other files are ignored.
  - Names starting with `.` are skipped. The Windows hidden attribute is not checked.
  - Resolve the root once. A missing root or a non-directory raises `IngestError("corpus folder not found")`.
  - Every candidate must satisfy `resolved.is_relative_to(resolved_root)`. A string-prefix check is forbidden.
  - An entry is a link when `os.path.normcase(resolved) != os.path.normcase(lexical)`. This catches symlinks and Windows junctions.
  - A link pointing outside is skipped with `WARNING`. A link pointing inside is skipped with `DEBUG`. Walk without following links.
  - A sibling folder such as `corpus-evil` is never read.
  - An `OSError` from `resolve()` skips that entry with `WARNING`.
- **Text and Markdown**
  - Check the size before reading (`file is too large`).
  - Decode UTF-8 with `errors="replace"` and drop a leading BOM.
  - Binary means a NUL in the first 8,192 bytes or more than 30% U+FFFD (`file is not text`).
  - Empty or whitespace-only gives `file is empty`.
  - Result is one page with `number=None`.
- **PDF**
  - Check the size first.
  - Check `reader.is_encrypted` before reading the page count.
  - Check the page count before extracting. More than `max_pdf_pages` raises `too many pages`, never truncated.
  - Page numbers are 1-based. A page with no text is left out but numbering is kept.
- **All files**
  - `load_document` re-resolves the path and requires it inside the corpus, otherwise `IngestError("path is outside the corpus")`.
  - An `OSError` becomes `IngestError("file could not be read")`.
  - Messages carry the corpus-relative path plus fixed wording only. No absolute path and no raw extractor or `OSError` text.
  - Chain causes with `raise ... from exc`.
- **`load_corpus`**
  - Catch `IngestError` per file only. Return `SkippedFile(source, reason)`.
  - Log each skip at `WARNING` with the path through `safe_log_text`. Never log document text.
  - Other exceptions are not caught.
- No cleaning, chunking or writing. Nothing from a document is executed.

### Decision to confirm at `start` (spec section 10, note from spec 05)

`pypdf` can raise exceptions other than `PyPdfError` on broken PDFs. Proposed:
- Wrap only the `pypdf` calls (open, page count, per-page text) in one narrow `except Exception` that raises `IngestError("pdf could not be read")` with `from exc`. Add a comment saying why.
- Keep `PyPdfError` for encrypted vs corrupt where distinguishable.
- Add a test where a fake page raises `KeyError`.
- Check `is_encrypted` before the page count.

Other open points, with the assumption to keep:
- Skip all links, even those pointing inside the corpus. Please confirm.
- Skip dot-prefixed names only.
- Keep Markdown front matter and code fences as text.

## Notes

### Errors

All failures are `IngestError` (a `RagError`) with these fixed wordings:

| Wording | Raised by |
|---|---|
| `corpus folder not found` | `discover_files` |
| `path is outside the corpus` | `load_document` |
| `file is too large` | text and PDF loaders |
| `file is not text` | text loader |
| `file is empty` | text loader |
| `too many pages` | PDF loader |
| `pdf is encrypted` | PDF loader |
| `pdf could not be read` | PDF loader |
| `pdf has no extractable text` | PDF loader |
| `file could not be read` | any loader (`OSError`) |
| `unsupported file type` | `load_document`: not `.pdf`/`.txt`/`.md`, a dot-prefixed part, or a `:` in a name on Windows (added in review, not in the spec) |
| `path is a link` | `load_document`: the path goes through a link, even one inside the corpus (added in review, not in the spec) |

`load_corpus` turns every `IngestError` into a `SkippedFile` and a `WARNING`. It raises nothing for a bad file. These errors never reach the model. They are for the ingest log and the user only.

### Boundaries

- Import direction: `discover.py` imports `errors`, `logtext` and stdlib only. `loaders.py` imports `config` (Settings), `errors`, `logtext`, stdlib and `pypdf`. Nothing here imports `agent`, `llm`, `embeddings` or `store`.
- No `print` (logging only). `mypy --strict` must pass on `src`. Ruff line length is 100.
- Loaders are read-only. No write, rename or delete.
- Limits come from `Settings`: `max_ingest_file_bytes` and `max_pdf_pages`. The binary constants live in `loaders.py`.
- Never touch `data/corpus` in tests.

### Test Scenarios

Every test uses the `corpus` fixture and `Corpus.assert_unchanged(snapshot)` on the outside file and the corpus. No LLM or network. Settings come from a small test-built `Settings` (check how `tests/test_config.py` builds one).

`tests/test_discover.py`:
- Nested folders are found.
- Unsupported types are ignored.
- Hidden entries are skipped.
- Upper-case extensions are accepted.
- Order is deterministic and sorted by `as_posix()`.
- A missing corpus raises `corpus folder not found`.
- A file passed as the corpus root raises the same error.
- A link pointing outside is skipped. Skip the test with a clear reason if the OS does not allow creating a link. Use a junction on Windows via `mklink /J` where symlinks need rights.
- A link pointing inside is skipped.
- A sibling `corpus-evil` folder is never read (US-1).

`tests/test_loaders.py`:
- Normal text, Markdown, empty, whitespace-only, oversized, binary (NUL, and >30% U+FFFD), bad UTF-8, and a BOM.
- A valid 3-page PDF has pages numbered 1 to 3 (US-3).
- An encrypted PDF, a corrupt PDF, and a scanned PDF (US-4).
- A PDF over the page cap raises `too many pages`.
- A fake page raising `KeyError` becomes `pdf could not be read`.
- A missing file gives `file could not be read`.
- `load_document` with an outside path gives `path is outside the corpus`.
- `load_corpus` with a good note, an empty file and a corrupt PDF returns 1 document and 2 skipped (US-2).
- Error text and `WARNING` logs contain no absolute path and no document text.

### Review decisions and deferred items

Decided in review rounds 1 and 2 (the two new wordings above are not in the spec; add them to spec 06 when it is closed):
- `load_document` re-applies the discovery rules (supported type, no dot-names, no links) as defense in depth.
- `DocumentError(IngestError)` carries `source` and `reason`. `SkippedFile.reason` is the fixed wording only. `str(exc)` sanitizes the source with `safe_log_text`.
- A PDF with an `/Encrypt` entry is refused, even an owner-password-only one that `pypdf` could open with the empty password (accepted: simple and predictable).

Deferred (not part of spec 06):
- R2-S5: `os.walk` has no `onerror`, so a folder that cannot be listed is skipped without a `WARNING`. Candidate for spec 10.
- R2-S7: `pypdf` logs through its own `pypdf` logger and can include text from the document. Raise that logger to `ERROR` where logging is configured (`cli.py` and `scripts/ingest.py`).
- R2-S8: for a caller-supplied outside path, a missing file and an existing file give different reasons. Only matters if the file list is ever model-influenced, which it must not be.
- S4 (spec section 9): no cap on extracted text per document. Consider one in spec 10.

### Milestones

| # | Hours | Work |
|---|---|---|
| M1 | 1.5 | `discover_files`: types, hidden entries, order |
| M2 | 1.5 | containment and link handling |
| M3 | 1.5 | text and Markdown loader |
| M4 | 2 | PDF loader and its failure mapping |
| M5 | 2 | tests and `load_corpus` |

### Definition of Done

`pytest -q`, `ruff check .`, `ruff format --check .` and `mypy src` all pass through `.venv`. The spec status is updated.

## History

<!-- Newest first. Add an entry here when a feature is completed; older entries move to feature-history.md -->
- **retrieval-stack-decision** (2026-12-21): Created `docs/retrieval-decisions.md` (verified M1–M4 comparison & decisions for `fastembed==0.9.1` / `BAAI/bge-small-en-v1.5`, stdlib `sqlite3` + `numpy==2.2.6`, `pypdf==7.4.2`), pinned `requirements.txt`, and updated `.env.example`.
- **text-cleaning-and-log-sanitization** (2026-12-21): Implemented `src/agentic_rag/tools/__init__.py`, `src/agentic_rag/tools/_text.py` (`clean_text`, `TRUNCATION_MARKER_TEMPLATE`), `src/agentic_rag/logtext.py` (`safe_log_text`, `DEFAULT_LOG_CHARS`), `tests/test_text.py`, and `tests/test_logtext.py`.
- **shared-types-and-test-harness** (2026-12-21): Implemented `src/agentic_rag/models.py` (frozen dataclasses and validation), `tests/fakes.py` (`FakeLLM`, `FakeEmbedder`, `assert_history_valid`, response builders), `tests/conftest.py` (`Corpus`, `corpus`, `index_dir`), and tests (`test_models.py`, `test_fakes.py`, `test_corpus_fixture.py`).
- **errors-and-configuration** (2026-12-21): Implemented `src/agentic_rag/errors.py` (exception hierarchy), `src/agentic_rag/config.py` (`DEFAULT_*` constants, frozen `Settings`, `load_settings` with validation), `tests/test_errors.py`, `tests/test_config.py`, and updated `.env.example`.
- **environment-and-tooling** (2026-12-21): Created `.venv/`, pinned `requirements.txt` and `requirements-dev.txt`, configured `pyproject.toml`, `src/agentic_rag/__init__.py`, `.env.example`, `.gitignore`, `tests/test_package.py`, throwaway `data/corpus/`, initialized `main`, and published to `https://github.com/Thejus26/agentic-rag`.
