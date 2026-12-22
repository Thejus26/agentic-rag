"""Tests for document loaders and load_corpus."""

from __future__ import annotations

import copy
import logging
import os
import pickle
import shutil
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from pypdf import PasswordType, PdfReader
from pypdf.errors import FileNotDecryptedError

from agentic_rag.config import Settings, load_settings
from agentic_rag.errors import IngestError
from agentic_rag.ingest.loaders import DocumentError, load_corpus, load_document
from tests.conftest import Corpus
from tests.helpers import build_pdf_bytes, build_scanned_pdf_bytes, make_dir_link

LOADERS_LOGGER = "agentic_rag.ingest.loaders"
ENCRYPTED_FIXTURE = Path(__file__).parent / "fixtures" / "encrypted.pdf"


def _make_settings(
    corpus_root: Path,
    *,
    max_ingest_file_bytes: int = 10 * 1024 * 1024,
    max_pdf_pages: int = 200,
) -> Settings:
    return load_settings(
        env={
            "LLM_API_KEY": "test-key",
            "MODEL_NAME": "gpt-4o-mini",
            "EMBEDDING_MODEL": "BAAI/bge-small-en-v1.5",
            "CORPUS_DIR": str(corpus_root),
            "INDEX_DIR": str(corpus_root.parent / "index"),
            "MAX_INGEST_FILE_BYTES": str(max_ingest_file_bytes),
            "MAX_PDF_PAGES": str(max_pdf_pages),
        }
    )


def _assert_no_host_path(text: str, corpus: Corpus) -> None:
    """Fail if *text* holds an absolute host path in its native or POSIX spelling."""
    for base in (corpus.root, corpus.root.resolve(), corpus.tmp_path, corpus.tmp_path.resolve()):
        assert str(base) not in text
        assert base.as_posix() not in text


def test_load_text_and_markdown(corpus: Corpus) -> None:
    """Normal .txt and .md files load as a single Page(number=None)."""
    (corpus.root / "note.txt").write_text("Hello world", encoding="utf-8")
    (corpus.root / "doc.md").write_bytes(b"# Title\n\nBody")
    settings = _make_settings(corpus.root)

    snap = corpus.snapshot()
    txt_doc = load_document(corpus.root, Path("note.txt"), settings)
    md_doc = load_document(corpus.root, Path("doc.md"), settings)
    corpus.assert_unchanged(snap)

    assert txt_doc.source == "note.txt"
    assert len(txt_doc.pages) == 1
    assert txt_doc.pages[0].number is None
    assert txt_doc.pages[0].text == "Hello world"

    assert md_doc.source == "doc.md"
    assert md_doc.pages[0].text == "# Title\n\nBody"


def test_load_text_bom_and_bad_utf8(corpus: Corpus) -> None:
    """Leading BOM is stripped and minor bad UTF-8 bytes are replaced."""
    (corpus.root / "bom.txt").write_bytes(b"\xef\xbb\xbfHello BOM")
    (corpus.root / "bad_utf8.txt").write_bytes(b"Hello \xff world")
    settings = _make_settings(corpus.root)

    snap = corpus.snapshot()
    bom_doc = load_document(corpus.root, Path("bom.txt"), settings)
    bad_doc = load_document(corpus.root, Path("bad_utf8.txt"), settings)
    corpus.assert_unchanged(snap)

    assert bom_doc.pages[0].text == "Hello BOM"
    assert bad_doc.pages[0].text == "Hello \ufffd world"


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("empty.txt", b""),
        ("whitespace.txt", b"   \n\t  "),
    ],
)
def test_load_text_empty_raises(corpus: Corpus, filename: str, content: bytes) -> None:
    """Empty or whitespace-only text files raise IngestError('file is empty')."""
    (corpus.root / filename).write_bytes(content)
    settings = _make_settings(corpus.root)

    snap = corpus.snapshot()
    with pytest.raises(IngestError, match="file is empty"):
        load_document(corpus.root, Path(filename), settings)
    corpus.assert_unchanged(snap)


def test_load_text_binary_nul_and_replacement_ratio(corpus: Corpus) -> None:
    """Files with NUL bytes or >30% U+FFFD raise IngestError('file is not text')."""
    (corpus.root / "nul.txt").write_bytes(b"abc\x00def")
    (corpus.root / "mostly_bad.txt").write_bytes(b"\xff" * 4 + b"a")
    settings = _make_settings(corpus.root)

    snap = corpus.snapshot()
    with pytest.raises(IngestError, match="file is not text"):
        load_document(corpus.root, Path("nul.txt"), settings)
    with pytest.raises(IngestError, match="file is not text"):
        load_document(corpus.root, Path("mostly_bad.txt"), settings)
    corpus.assert_unchanged(snap)


def test_load_text_oversized_raises(corpus: Corpus) -> None:
    """Files exceeding max_ingest_file_bytes raise IngestError('file is too large')."""
    (corpus.root / "big.txt").write_text("x" * 100, encoding="utf-8")
    settings = _make_settings(corpus.root, max_ingest_file_bytes=50)

    snap = corpus.snapshot()
    with pytest.raises(IngestError, match="file is too large"):
        load_document(corpus.root, Path("big.txt"), settings)
    corpus.assert_unchanged(snap)


def test_load_text_read_is_bounded_even_if_stat_lies(
    corpus: Corpus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file that grows after the size check is still refused, not read without bound."""
    (corpus.root / "big.txt").write_text("x" * 100, encoding="utf-8")
    settings = _make_settings(corpus.root, max_ingest_file_bytes=50)
    real_stat = Path.stat

    def small_stat(self: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        real = real_stat(self, *args, **kwargs)
        if self.name != "big.txt":
            return real
        fields = list(real)
        fields[6] = 1  # st_size
        return os.stat_result(fields)

    real_open = Path.open
    read_sizes: list[int] = []

    class _ReadSpy:
        def __init__(self, handle: Any) -> None:
            self._handle = handle

        def read(self, size: int = -1) -> bytes:
            read_sizes.append(size)
            data: bytes = self._handle.read(size)
            return data

        def __enter__(self) -> _ReadSpy:
            return self

        def __exit__(self, *exc_info: object) -> None:
            self._handle.close()

    def spy_open(self: Path, *args: Any, **kwargs: Any) -> _ReadSpy:
        return _ReadSpy(real_open(self, *args, **kwargs))

    snap = corpus.snapshot()  # before patching: the snapshot itself reads files
    monkeypatch.setattr(Path, "stat", small_stat)
    monkeypatch.setattr(Path, "open", spy_open)

    with pytest.raises(IngestError, match="file is too large"):
        load_document(corpus.root, Path("big.txt"), settings)
    monkeypatch.undo()
    corpus.assert_unchanged(snap)

    # The read itself is capped at one byte over the limit, never unbounded.
    assert read_sizes == [51]


def test_load_directory_named_like_a_file_raises(corpus: Corpus) -> None:
    """A folder named like a document is not a regular file and is refused."""
    (corpus.root / "folder.txt").mkdir()
    settings = _make_settings(corpus.root)

    snap = corpus.snapshot()
    with pytest.raises(IngestError, match="file could not be read"):
        load_document(corpus.root, Path("folder.txt"), settings)
    corpus.assert_unchanged(snap)


def test_load_valid_3_page_pdf(corpus: Corpus) -> None:
    """A valid 3-page PDF loads with 1-based page numbers 1..3."""
    pdf_bytes = build_pdf_bytes(["Page one", "Page two", "Page three"])
    (corpus.root / "three.pdf").write_bytes(pdf_bytes)
    settings = _make_settings(corpus.root)

    snap = corpus.snapshot()
    doc = load_document(corpus.root, Path("three.pdf"), settings)
    corpus.assert_unchanged(snap)

    assert doc.source == "three.pdf"
    assert [p.number for p in doc.pages] == [1, 2, 3]
    assert "Page one" in doc.pages[0].text
    assert "Page two" in doc.pages[1].text
    assert "Page three" in doc.pages[2].text


def test_encrypted_fixture_really_is_encrypted(corpus: Corpus) -> None:
    """Sanity check for the checked-in fixture: pypdf sees it as encrypted and cannot open it."""
    shutil.copyfile(ENCRYPTED_FIXTURE, corpus.root / "encrypted.pdf")

    snap = corpus.snapshot()
    reader = PdfReader(corpus.root / "encrypted.pdf")
    assert reader.is_encrypted
    assert reader.decrypt("") == PasswordType.NOT_DECRYPTED
    with pytest.raises(FileNotDecryptedError):
        len(reader.pages)  # why the loader checks is_encrypted before the page count
    corpus.assert_unchanged(snap)


def test_load_pdf_encrypted_raises(corpus: Corpus) -> None:
    """An encrypted PDF raises IngestError('pdf is encrypted')."""
    shutil.copyfile(ENCRYPTED_FIXTURE, corpus.root / "encrypted.pdf")
    settings = _make_settings(corpus.root)

    snap = corpus.snapshot()
    with pytest.raises(IngestError, match="pdf is encrypted"):
        load_document(corpus.root, Path("encrypted.pdf"), settings)
    corpus.assert_unchanged(snap)


def test_load_pdf_corrupt_raises(corpus: Corpus) -> None:
    """A corrupt PDF raises IngestError('pdf could not be read')."""
    (corpus.root / "bad.pdf").write_bytes(b"not a pdf at all")
    settings = _make_settings(corpus.root)

    snap = corpus.snapshot()
    with pytest.raises(IngestError, match="pdf could not be read"):
        load_document(corpus.root, Path("bad.pdf"), settings)
    corpus.assert_unchanged(snap)


def test_load_pdf_scanned_raises(corpus: Corpus) -> None:
    """A PDF whose pages have no text raises IngestError('pdf has no extractable text')."""
    (corpus.root / "scanned.pdf").write_bytes(build_scanned_pdf_bytes(2))
    settings = _make_settings(corpus.root)

    snap = corpus.snapshot()
    with pytest.raises(IngestError, match="pdf has no extractable text"):
        load_document(corpus.root, Path("scanned.pdf"), settings)
    corpus.assert_unchanged(snap)


def test_load_pdf_over_page_cap_raises(corpus: Corpus) -> None:
    """A PDF exceeding max_pdf_pages raises IngestError('too many pages')."""
    (corpus.root / "many.pdf").write_bytes(build_pdf_bytes(["a", "b", "c"]))
    settings = _make_settings(corpus.root, max_pdf_pages=2)

    snap = corpus.snapshot()
    with pytest.raises(IngestError, match="too many pages"):
        load_document(corpus.root, Path("many.pdf"), settings)
    corpus.assert_unchanged(snap)


def test_load_pdf_oversized_is_refused_before_parsing(corpus: Corpus) -> None:
    """A PDF over the size cap is refused without ever calling the PDF parser."""
    pdf_bytes = build_pdf_bytes(["hello"])
    (corpus.root / "big.pdf").write_bytes(pdf_bytes)
    settings = _make_settings(corpus.root, max_ingest_file_bytes=len(pdf_bytes) - 1)

    snap = corpus.snapshot()
    with (
        patch("agentic_rag.ingest.loaders.PdfReader") as reader_cls,
        pytest.raises(IngestError, match="file is too large"),
    ):
        load_document(corpus.root, Path("big.pdf"), settings)
    corpus.assert_unchanged(snap)
    reader_cls.assert_not_called()


def test_load_pdf_fake_page_keyerror(corpus: Corpus) -> None:
    """A pypdf page raising KeyError maps to IngestError, chained, without the raw text."""
    (corpus.root / "ok.pdf").write_bytes(build_pdf_bytes(["hello"]))
    settings = _make_settings(corpus.root)

    class _BrokenPage:
        def extract_text(self) -> str:
            raise KeyError("Contents")

    class _BrokenReader:
        is_encrypted = False
        pages = [_BrokenPage()]

    snap = corpus.snapshot()
    with (
        patch("agentic_rag.ingest.loaders.PdfReader", return_value=_BrokenReader()),
        pytest.raises(IngestError, match="pdf could not be read") as excinfo,
    ):
        load_document(corpus.root, Path("ok.pdf"), settings)
    corpus.assert_unchanged(snap)

    assert isinstance(excinfo.value.__cause__, KeyError)
    assert "Contents" not in str(excinfo.value)


def test_load_pdf_parser_oserror_does_not_leak_text(corpus: Corpus) -> None:
    """An OSError raised inside the parser becomes a fixed message with no raw path."""
    (corpus.root / "ok.pdf").write_bytes(build_pdf_bytes(["hello"]))
    settings = _make_settings(corpus.root)
    leaky = PermissionError("C:\\secret-host-folder\\ok.pdf")

    snap = corpus.snapshot()
    with (
        patch("agentic_rag.ingest.loaders.PdfReader", side_effect=leaky),
        pytest.raises(IngestError, match="pdf could not be read") as excinfo,
    ):
        load_document(corpus.root, Path("ok.pdf"), settings)
    corpus.assert_unchanged(snap)

    assert excinfo.value.__cause__ is leaky
    assert "secret-host-folder" not in str(excinfo.value)


def test_load_pdf_encrypted_is_checked_before_the_page_count(corpus: Corpus) -> None:
    """An encrypted PDF is refused without reading its pages."""
    (corpus.root / "enc.pdf").write_bytes(build_pdf_bytes(["hello"]))
    settings = _make_settings(corpus.root)

    class _EncryptedReader:
        is_encrypted = True

        @property
        def pages(self) -> list[Any]:
            raise AssertionError("pages must not be read for an encrypted PDF")

    snap = corpus.snapshot()
    with (
        patch("agentic_rag.ingest.loaders.PdfReader", return_value=_EncryptedReader()),
        pytest.raises(IngestError, match="pdf is encrypted"),
    ):
        load_document(corpus.root, Path("enc.pdf"), settings)
    corpus.assert_unchanged(snap)


def test_load_pdf_page_cap_is_checked_before_extraction(corpus: Corpus) -> None:
    """Too many pages is refused before any page text is extracted."""
    (corpus.root / "many.pdf").write_bytes(build_pdf_bytes(["hello"]))
    settings = _make_settings(corpus.root, max_pdf_pages=2)

    class _Page:
        def extract_text(self) -> str:
            raise AssertionError("no page may be extracted over the page cap")

    class _Reader:
        is_encrypted = False
        pages = [_Page(), _Page(), _Page()]

    snap = corpus.snapshot()
    with (
        patch("agentic_rag.ingest.loaders.PdfReader", return_value=_Reader()),
        pytest.raises(IngestError, match="too many pages"),
    ):
        load_document(corpus.root, Path("many.pdf"), settings)
    corpus.assert_unchanged(snap)


def test_load_missing_file_raises(corpus: Corpus) -> None:
    """A missing file raises IngestError('file could not be read')."""
    settings = _make_settings(corpus.root)

    snap = corpus.snapshot()
    with pytest.raises(IngestError, match="file could not be read") as excinfo:
        load_document(corpus.root, Path("missing.txt"), settings)
    corpus.assert_unchanged(snap)

    assert str(excinfo.value).startswith("missing.txt: ")
    _assert_no_host_path(str(excinfo.value), corpus)


def test_load_read_oserror_becomes_fixed_message(corpus: Corpus) -> None:
    """An OSError while reading (for example permission denied) never leaks its text."""
    (corpus.root / "note.txt").write_text("hello", encoding="utf-8")
    settings = _make_settings(corpus.root)
    leaky = PermissionError("C:\\secret-host-folder\\note.txt")

    snap = corpus.snapshot()
    with (
        patch.object(Path, "open", side_effect=leaky),
        pytest.raises(IngestError, match="file could not be read") as excinfo,
    ):
        load_document(corpus.root, Path("note.txt"), settings)
    corpus.assert_unchanged(snap)

    assert excinfo.value.__cause__ is leaky
    assert "secret-host-folder" not in str(excinfo.value)


def test_load_document_outside_path_raises(corpus: Corpus) -> None:
    """An outside relative path raises IngestError('path is outside the corpus')."""
    settings = _make_settings(corpus.root)
    rel_outside = Path("..") / corpus.outside.name

    snap = corpus.snapshot()
    with pytest.raises(IngestError, match="path is outside the corpus") as excinfo:
        load_document(corpus.root, rel_outside, settings)
    corpus.assert_unchanged(snap)

    _assert_no_host_path(str(excinfo.value), corpus)
    assert "TOP SECRET" not in str(excinfo.value)


def test_load_document_absolute_path_is_refused_without_leaking_it(corpus: Corpus) -> None:
    """An absolute path is refused and its text is not echoed in the error."""
    settings = _make_settings(corpus.root)

    snap = corpus.snapshot()
    with pytest.raises(IngestError, match="path is outside the corpus") as excinfo:
        load_document(corpus.root, corpus.outside, settings)
    corpus.assert_unchanged(snap)

    _assert_no_host_path(str(excinfo.value), corpus)
    assert corpus.outside.name not in str(excinfo.value)


def test_load_document_refuses_link_that_resolves_outside(corpus: Corpus) -> None:
    """A file link inside the corpus that points outside it is refused at load time."""
    link = corpus.root / "leak.txt"
    try:
        link.symlink_to(corpus.outside)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"OS does not allow creating a file symlink: {exc}")
    settings = _make_settings(corpus.root)

    snap = corpus.snapshot()
    with pytest.raises(IngestError, match="path is outside the corpus") as excinfo:
        load_document(corpus.root, Path("leak.txt"), settings)
    corpus.assert_unchanged(snap)

    assert "TOP SECRET" not in str(excinfo.value)


@pytest.mark.skipif(os.name != "nt", reason="drive and UNC syntax is Windows-only")
@pytest.mark.parametrize("raw", ["C:foo.txt", "\\foo.txt", "\\\\server\\share\\x.txt"])
def test_load_document_refuses_drive_and_unc_paths(corpus: Corpus, raw: str) -> None:
    """Paths with a drive or root but not fully absolute are refused and never echoed."""
    settings = _make_settings(corpus.root)

    snap = corpus.snapshot()
    with pytest.raises(DocumentError, match="path is outside the corpus") as excinfo:
        load_document(corpus.root, Path(raw), settings)
    docs, skipped = load_corpus(corpus.root, [Path(raw)], settings)
    corpus.assert_unchanged(snap)

    assert excinfo.value.source == "<absolute path>"
    assert "foo" not in str(excinfo.value)
    assert "server" not in str(excinfo.value)
    assert docs == []
    assert [(s.source, s.reason) for s in skipped] == [
        ("<absolute path>", "path is outside the corpus")
    ]


@pytest.mark.parametrize("name", [".hidden.txt", ".git/config.md", "notes.docx", "no_suffix"])
def test_load_document_refuses_hidden_and_unsupported(corpus: Corpus, name: str) -> None:
    """load_document applies the discovery rules too: no dot-names and only supported types."""
    path = corpus.root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("some text", encoding="utf-8")
    settings = _make_settings(corpus.root)

    snap = corpus.snapshot()
    with pytest.raises(DocumentError, match="unsupported file type") as excinfo:
        load_document(corpus.root, Path(name), settings)
    corpus.assert_unchanged(snap)

    assert excinfo.value.reason == "unsupported file type"
    assert "some text" not in str(excinfo.value)


@pytest.mark.skipif(os.name != "nt", reason="alternate data streams are an NTFS feature")
def test_load_document_refuses_alternate_data_stream(corpus: Corpus) -> None:
    """A name with a colon (NTFS alternate data stream) is never loaded."""
    try:
        (corpus.root / "note:stream.txt").write_text("hidden stream", encoding="utf-8")
    except OSError as exc:
        pytest.skip(f"file system has no alternate data streams: {exc}")
    settings = _make_settings(corpus.root)

    snap = corpus.snapshot()
    with pytest.raises(IngestError) as excinfo:
        load_document(corpus.root, Path("note:stream.txt"), settings)
    corpus.assert_unchanged(snap)

    assert "hidden stream" not in str(excinfo.value)
    assert getattr(excinfo.value, "reason", "") in {
        "unsupported file type",
        "file could not be read",
    }


def test_load_document_refuses_a_path_through_a_link_inside_the_corpus(corpus: Corpus) -> None:
    """A link that stays inside the corpus is still not followed (discovery skips all links)."""
    make_dir_link(corpus.root / "inside_link", corpus.root / "archive")
    settings = _make_settings(corpus.root)

    snap = corpus.snapshot()
    with pytest.raises(DocumentError, match="path is a link") as excinfo:
        load_document(corpus.root, Path("inside_link/old-notes.txt"), settings)
    corpus.assert_unchanged(snap)

    assert excinfo.value.reason == "path is a link"


def test_load_document_accepts_a_redundant_dot_segment(corpus: Corpus) -> None:
    """A path such as sub/../file.txt is not a link: it normalizes to the same file."""
    settings = _make_settings(corpus.root)

    snap = corpus.snapshot()
    doc = load_document(corpus.root, Path("archive") / ".." / "budget-q2.txt", settings)
    corpus.assert_unchanged(snap)

    assert "Q2 Engineering Budget" in doc.pages[0].text


def test_load_document_embedded_nul_is_a_fixed_read_error(corpus: Corpus) -> None:
    """A NUL in a caller-supplied name becomes IngestError, not a ValueError."""
    settings = _make_settings(corpus.root)

    snap = corpus.snapshot()
    with pytest.raises(IngestError, match="file could not be read"):
        load_document(corpus.root, Path("a\x00.txt"), settings)
    corpus.assert_unchanged(snap)


def test_document_error_message_is_sanitized_but_source_is_raw(corpus: Corpus) -> None:
    """A newline in a file name cannot forge a log line through str(exc)."""
    settings = _make_settings(corpus.root)
    odd = Path("a\nFAKE LOG LINE.txt")

    snap = corpus.snapshot()
    with pytest.raises(DocumentError) as excinfo:
        load_document(corpus.root, odd, settings)
    corpus.assert_unchanged(snap)

    assert "\n" not in str(excinfo.value)
    assert excinfo.value.source == "a\nFAKE LOG LINE.txt"
    assert excinfo.value.reason == "file could not be read"


def test_document_error_can_be_copied_and_pickled() -> None:
    """The exception keeps source and reason through copy and pickle (process pools, spec 10)."""
    original = DocumentError("dir/a.txt", "file is empty")

    for clone in (copy.copy(original), pickle.loads(pickle.dumps(original))):  # noqa: S301
        assert isinstance(clone, DocumentError)
        assert (clone.source, clone.reason) == ("dir/a.txt", "file is empty")
        assert str(clone) == "dir/a.txt: file is empty"


def test_load_document_resolving_outside_is_refused_without_link_rights(
    corpus: Corpus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A path that resolves outside the corpus is refused, even where links cannot be made."""
    (corpus.root / "leak.txt").write_text("stand-in for a link", encoding="utf-8")
    settings = _make_settings(corpus.root)
    real_resolve = Path.resolve
    outside = corpus.outside.resolve()

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "leak.txt":
            return outside
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fake_resolve)

    snap = corpus.snapshot()
    with pytest.raises(IngestError, match="path is outside the corpus") as excinfo:
        load_document(corpus.root, Path("leak.txt"), settings)
    monkeypatch.undo()
    corpus.assert_unchanged(snap)

    assert "TOP SECRET" not in str(excinfo.value)
    _assert_no_host_path(str(excinfo.value), corpus)


def test_load_corpus_skips_bad_files_and_logs_safely(
    corpus: Corpus,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """load_corpus returns good docs + SkippedFile records, without leaking paths or text."""
    secret_text = "CONFIDENTIAL_DOC_BODY_12345"
    (corpus.root / "good.txt").write_text(secret_text, encoding="utf-8")
    (corpus.root / "empty.txt").write_text("", encoding="utf-8")
    (corpus.root / "broken.pdf").write_bytes(b"corrupt")
    settings = _make_settings(corpus.root)

    files = [Path("good.txt"), Path("empty.txt"), Path("broken.pdf")]
    snap = corpus.snapshot()
    with caplog.at_level(logging.WARNING, logger=LOADERS_LOGGER):
        docs, skipped = load_corpus(corpus.root, files, settings)
    corpus.assert_unchanged(snap)

    assert len(docs) == 1
    assert docs[0].source == "good.txt"
    assert {s.source: s.reason for s in skipped} == {
        "empty.txt": "file is empty",
        "broken.pdf": "pdf could not be read",
    }

    loader_records = [r for r in caplog.records if r.name == LOADERS_LOGGER]
    assert len(loader_records) == 2
    for record in loader_records:
        msg = record.getMessage()
        assert secret_text not in msg
        _assert_no_host_path(msg, corpus)
    for item in skipped:
        assert secret_text not in item.reason
        _assert_no_host_path(item.source + item.reason, corpus)


def test_load_corpus_absolute_path_is_skipped_without_leaking_it(corpus: Corpus) -> None:
    """An absolute path in the file list is skipped and never copied into SkippedFile."""
    (corpus.root / "good.txt").write_text("hello", encoding="utf-8")
    settings = _make_settings(corpus.root)

    snap = corpus.snapshot()
    docs, skipped = load_corpus(corpus.root, [Path("good.txt"), corpus.outside], settings)
    corpus.assert_unchanged(snap)

    assert [d.source for d in docs] == ["good.txt"]
    assert len(skipped) == 1
    assert skipped[0].reason == "path is outside the corpus"
    _assert_no_host_path(skipped[0].source + skipped[0].reason, corpus)
    assert corpus.outside.name not in skipped[0].source


def test_load_corpus_does_not_catch_other_exceptions(corpus: Corpus) -> None:
    """Only IngestError is handled per file; a programming error still propagates."""
    settings = _make_settings(corpus.root)

    snap = corpus.snapshot()
    with (
        patch("agentic_rag.ingest.loaders.load_document", side_effect=RuntimeError("bug")),
        pytest.raises(RuntimeError, match="bug"),
    ):
        load_corpus(corpus.root, [Path("budget-q2.txt")], settings)
    corpus.assert_unchanged(snap)
