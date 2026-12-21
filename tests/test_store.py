"""Tests for the vector store protocol and SQLite + NumPy implementation."""

from __future__ import annotations

import ast
import logging
import math
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from agentic_rag.errors import IngestError, RetrievalIndexError
from agentic_rag.models import Chunk
from agentic_rag.store import (
    INDEX_DB_NAME,
    INDEX_FILE_NAMES,
    INDEX_JOURNAL_NAME,
    SCHEMA_VERSION,
    IndexMetadata,
    ReadableStore,
    VectorStore,
    create_store,
    open_store,
)
from tests.conftest import Corpus
from tests.fakes import FakeEmbedder, InMemoryVectorStore

# Literal spec 09 texts (requirement 8). Not imported from store.py, so a typo there fails here.
EXPECT_NOT_FOUND = "the document index was not found, run scripts/ingest.py"
EXPECT_UNREADABLE = "the document index is unreadable"
EXPECT_EMPTY = "the document index is empty"
EXPECT_MODEL = "the index was built with a different embedding model"
EXPECT_DIMENSION = "the index was built with a different vector size"
EXPECT_CHUNK_SETTINGS = "the index was built with different chunk settings"
EXPECT_FORMAT = "the index format is not supported"
_DIM = 64
_META = IndexMetadata(
    embedding_model="fake-embedder",
    dimension=_DIM,
    chunk_size=1000,
    chunk_overlap=200,
)
_SECRET = "secret chunk text"
_STORE_SRC = Path(__file__).resolve().parent.parent / "src" / "agentic_rag" / "store.py"


def _chunk(
    cid: str, text: str, source: str = "notes.md", index: int = 0, page: int | None = None
) -> Chunk:
    return Chunk(id=cid, source=source, page=page, index=index, text=text)


def _unit(position: int, value: float = 1.0) -> list[float]:
    vec = [0.0] * _DIM
    vec[position] = value
    return vec


def _standard() -> tuple[list[Chunk], list[list[float]]]:
    """Three topical chunks plus two chunks with identical vectors (a tie)."""
    chunks = [
        _chunk("c1", "The Q2 budget allocates 40k to infrastructure."),
        _chunk("c2", "Lunch menu includes pasta and salad."),
        _chunk("c3", "Budget review meeting is on Friday."),
        _chunk("t2", "tie text"),
        _chunk("t1", "tie text"),
    ]
    return chunks, FakeEmbedder(_DIM).embed([c.text for c in chunks])


def _build_index(index_dir: Path, text: str = _SECRET, meta: IndexMetadata = _META) -> None:
    ws = create_store(index_dir, meta)
    ws.add([_chunk("c1", text)], FakeEmbedder(_DIM).embed([text]))
    ws.save()


def _edit_db(index_dir: Path, sql: str, params: tuple[Any, ...] = ()) -> None:
    conn = sqlite3.connect(index_dir / INDEX_DB_NAME)
    try:
        with conn:
            conn.execute(sql, params)
    finally:
        conn.close()


@pytest.fixture(params=["memory", "sqlite"])
def store(request: pytest.FixtureRequest, index_dir: Path) -> VectorStore:
    """An empty writable store of each kind."""
    if request.param == "memory":
        return InMemoryVectorStore(_META)
    return create_store(index_dir, _META)


@pytest.fixture(params=["memory", "sqlite", "reopened"])
def loaded(request: pytest.FixtureRequest, index_dir: Path) -> ReadableStore:
    """A populated store: in memory, the writable SQLite store, and the reopened read-only one."""
    chunks, vectors = _standard()
    if request.param == "memory":
        mem = InMemoryVectorStore(_META)
        mem.add(chunks, vectors)
        return mem
    ws = create_store(index_dir, _META)
    ws.add(chunks, vectors)
    if request.param == "sqlite":
        return ws
    ws.save()
    return open_store(index_dir, _META)


# --- Protocol tests (in-memory fake, writable SQLite store, reopened read-only store) ---


def test_query_ranks_best_first(loaded: ReadableStore) -> None:
    q_vec = FakeEmbedder(_DIM).embed(["Q2 budget"])[0]
    hits = loaded.query(q_vec, top_k=5)

    assert [h.chunk.id for h in hits[:2]] == ["c1", "c3"]
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0 <= s <= 1.0 and not math.isnan(s) for s in scores)


def test_query_top_k_caps_and_exceeds_count(loaded: ReadableStore) -> None:
    q_vec = FakeEmbedder(_DIM).embed(["Q2 budget"])[0]
    assert len(loaded.query(q_vec, top_k=2)) == 2
    assert len(loaded.query(q_vec, top_k=1)) == 1
    assert len(loaded.query(q_vec, top_k=100)) == loaded.count() == 5


def test_query_tie_breaks_by_id_ascending(loaded: ReadableStore) -> None:
    q_vec = FakeEmbedder(_DIM).embed(["tie text"])[0]
    hits = loaded.query(q_vec, top_k=2)
    assert [h.chunk.id for h in hits] == ["t1", "t2"]
    assert hits[0].score == hits[1].score


def test_query_zero_vector_scores_zero_no_nan(loaded: ReadableStore) -> None:
    hits = loaded.query([0.0] * _DIM, top_k=5)
    assert len(hits) == 5
    assert all(h.score == 0.0 for h in hits)
    assert [h.chunk.id for h in hits] == sorted(h.chunk.id for h in hits)


def test_query_wrong_vector_size_raises(loaded: ReadableStore) -> None:
    with pytest.raises(RetrievalIndexError) as exc_info:
        loaded.query([1.0, 2.0], top_k=1)
    assert str(exc_info.value) == "vector size does not match the index"


@pytest.mark.parametrize("top_k", [0, -1])
def test_query_invalid_top_k_raises(loaded: ReadableStore, top_k: int) -> None:
    with pytest.raises(ValueError):
        loaded.query([0.0] * _DIM, top_k=top_k)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_query_non_finite_vector_raises(loaded: ReadableStore, bad: float) -> None:
    with pytest.raises(ValueError):
        loaded.query([bad] + [0.0] * (_DIM - 1), top_k=1)


def test_query_on_empty_store_returns_nothing(store: VectorStore) -> None:
    assert store.query(_unit(0), top_k=3) == []
    assert store.count() == 0


def test_stored_zero_vector_scores_zero(store: VectorStore) -> None:
    store.add([_chunk("z", "zero"), _chunk("a", "axis")], [[0.0] * _DIM, _unit(0)])
    hits = store.query(_unit(0), top_k=2)
    assert [(h.chunk.id, h.score) for h in hits] == [("a", 1.0), ("z", 0.0)]


@pytest.mark.parametrize("magnitude", [3e38, 1e-30])
def test_extreme_magnitudes_do_not_overflow_or_underflow(
    store: VectorStore, magnitude: float
) -> None:
    vec = [magnitude, magnitude] + [0.0] * (_DIM - 2)
    store.add([_chunk("big", "x")], [vec])
    hits = store.query([1.0, 1.0] + [0.0] * (_DIM - 2), top_k=1)
    assert hits[0].score == pytest.approx(1.0)


def test_add_duplicate_id_raises_and_adds_nothing(store: VectorStore) -> None:
    store.add([_chunk("dup", "first")], [_unit(0)])
    with pytest.raises(IngestError, match="duplicate chunk id"):
        store.add([_chunk("new", "ok"), _chunk("dup", "second")], [_unit(1), _unit(2)])
    assert store.count() == 1


def test_add_duplicate_id_inside_one_batch_raises_and_adds_nothing(store: VectorStore) -> None:
    with pytest.raises(IngestError, match="duplicate chunk id"):
        store.add([_chunk("x", "one"), _chunk("x", "two")], [_unit(0), _unit(1)])
    assert store.count() == 0


@pytest.mark.parametrize(
    "bad_vecs",
    [
        [],
        [[1.0, 2.0]],
        [[float("nan")] + [0.0] * (_DIM - 1)],
        [[float("inf")] + [0.0] * (_DIM - 1)],
        [[float("-inf")] + [0.0] * (_DIM - 1)],
        [["a"] + [0.0] * (_DIM - 1)],
    ],
    ids=["unequal-count", "wrong-length", "nan", "inf", "-inf", "not-a-number"],
)
def test_add_invalid_inputs_raise_value_error_and_add_nothing(
    store: VectorStore, bad_vecs: list[list[Any]]
) -> None:
    with pytest.raises(ValueError):
        store.add([_chunk("c1", "text")], bad_vecs)
    assert store.count() == 0


def test_add_failure_in_later_vector_keeps_earlier_ones_out(store: VectorStore) -> None:
    with pytest.raises(ValueError):
        store.add([_chunk("a", "one"), _chunk("b", "two")], [_unit(0), [1.0]])
    assert store.count() == 0
    store.add([_chunk("a", "one")], [_unit(0)])  # "a" was not left half-registered
    assert store.count() == 1


def test_add_does_not_alias_the_callers_array(store: VectorStore) -> None:
    arr = np.array(_unit(0), dtype="<f4")
    store.add([_chunk("c1", "x")], [arr])  # type: ignore[list-item]
    arr[0] = np.nan
    hits = store.query(_unit(0), top_k=1)
    assert hits[0].score == pytest.approx(1.0)


# --- IndexMetadata ---


@pytest.mark.parametrize(
    "kwargs",
    [
        {"embedding_model": " "},
        {"dimension": 0},
        {"chunk_size": 0},
        {"chunk_overlap": -1},
        {"chunk_overlap": 1000},
    ],
)
def test_index_metadata_rejects_invalid_values(kwargs: dict[str, Any]) -> None:
    values: dict[str, Any] = {
        "embedding_model": "m",
        "dimension": 4,
        "chunk_size": 1000,
        "chunk_overlap": 200,
    }
    values.update(kwargs)
    with pytest.raises(ValueError):
        IndexMetadata(**values)


def test_create_store_rejects_non_current_schema_version(index_dir: Path) -> None:
    meta = IndexMetadata("m", 4, 1000, 200, schema_version=SCHEMA_VERSION + 1)
    with pytest.raises(ValueError):
        create_store(index_dir, meta)
    assert not index_dir.exists()


# --- Concrete SQLite store: save and reopen ---


def test_save_and_reopen_round_trips_chunks_metadata_and_ranking(index_dir: Path) -> None:
    chunks = [
        _chunk("p1", "Page three text, café ☕", source="docs/a.pdf", index=2, page=3),
        _chunk("p2", "Second chunk about budgets", source="b.md", index=0, page=None),
        _chunk("p3", "Third chunk about lunch", source="b.md", index=1, page=None),
    ]
    vectors = FakeEmbedder(_DIM).embed([c.text for c in chunks])
    ws = create_store(index_dir, _META)
    ws.add(chunks, vectors)
    ws.save()
    q_vec = FakeEmbedder(_DIM).embed(["budgets"])[0]
    expected_hits = ws.query(q_vec, top_k=3)

    rs = open_store(index_dir, _META)

    assert rs.metadata == _META
    assert rs.count() == 3
    reopened = rs.query(q_vec, top_k=3)
    assert [h.chunk for h in reopened] == [h.chunk for h in expected_hits]  # every field
    assert [h.score for h in reopened] == pytest.approx([h.score for h in expected_hits])
    assert {c.id: c for c in chunks}["p1"] in [h.chunk for h in reopened]  # page=3 survived


def test_open_store_returns_read_only_object(index_dir: Path) -> None:
    _build_index(index_dir)
    rs = open_store(index_dir, _META)
    assert not hasattr(rs, "add")
    assert not hasattr(rs, "save")


def test_index_in_a_folder_with_uri_special_characters(tmp_path: Path) -> None:
    folder = tmp_path / "idx #1 100%25 a b"
    _build_index(folder)
    assert open_store(folder, _META).count() == 1


def test_only_fixed_file_names_are_written(index_dir: Path) -> None:
    # Requirement 7: file names never come from chunk text or source names.
    ws = create_store(index_dir, _META)
    ws.add([_chunk("../evil", "../../evil.txt", source="we ird?.txt")], [_unit(0)])
    ws.save()
    assert {p.name for p in index_dir.iterdir()} <= set(INDEX_FILE_NAMES)
    assert open_store(index_dir, _META).count() == 1


def test_save_failure_raises_retrieval_index_error_without_path(index_dir: Path) -> None:
    ws = create_store(index_dir, _META)
    ws.add([_chunk("c1", "x")], [_unit(0)])
    index_dir.rmdir()  # the folder vanishes before save()
    with pytest.raises(RetrievalIndexError) as exc_info:
        ws.save()
    assert str(index_dir) not in str(exc_info.value)


# --- open_store refusals (requirement 8) ---


def _b_missing_folder(index_dir: Path) -> None:
    pass


def _b_empty_folder(index_dir: Path) -> None:
    index_dir.mkdir()


def _b_garbage(index_dir: Path) -> None:
    index_dir.mkdir()
    (index_dir / INDEX_DB_NAME).write_bytes(b"not a sqlite database" * 20)


def _b_truncated(index_dir: Path) -> None:
    _build_index(index_dir)
    db = index_dir / INDEX_DB_NAME
    db.write_bytes(db.read_bytes()[:60])


def _b_no_tables(index_dir: Path) -> None:
    index_dir.mkdir()
    conn = sqlite3.connect(index_dir / INDEX_DB_NAME)
    try:
        with conn:
            conn.execute("CREATE TABLE other (a)")
    finally:
        conn.close()


def _editing(sql: str, params: tuple[Any, ...] = ()) -> Callable[[Path], None]:
    def build(index_dir: Path) -> None:
        _build_index(index_dir)
        _edit_db(index_dir, sql, params)

    return build


def _b_empty_index(index_dir: Path) -> None:
    create_store(index_dir, _META).save()


def _b_future_format(index_dir: Path) -> None:
    """An index from a newer format: unknown version and no ``chunks`` table at all."""
    _b_no_tables(index_dir)
    _edit_db(index_dir, "CREATE TABLE index_meta (key TEXT, value TEXT)")
    _edit_db(
        index_dir,
        "INSERT INTO index_meta VALUES ('schema_version', '99'), ('embedding_model', 'm'), "
        "('dimension', '1'), ('chunk_size', '1'), ('chunk_overlap', '0')",
    )


_NAN_BLOB = np.full(_DIM, np.nan, dtype="<f4").tobytes()

_UNREADABLE_CASES: dict[str, tuple[Callable[[Path], None], str]] = {
    "missing-folder": (_b_missing_folder, EXPECT_NOT_FOUND),
    "empty-folder": (_b_empty_folder, EXPECT_UNREADABLE),
    "garbage-bytes": (_b_garbage, EXPECT_UNREADABLE),
    "truncated-file": (_b_truncated, EXPECT_UNREADABLE),
    "no-tables": (_b_no_tables, EXPECT_UNREADABLE),
    "missing-metadata-key": (
        _editing("DELETE FROM index_meta WHERE key = ?", ("chunk_size",)),
        EXPECT_UNREADABLE,
    ),
    "non-numeric-dimension": (
        _editing("UPDATE index_meta SET value = ? WHERE key = ?", ("abc", "dimension")),
        EXPECT_UNREADABLE,
    ),
    "zero-dimension": (
        _editing("UPDATE index_meta SET value = ? WHERE key = ?", ("0", "dimension")),
        EXPECT_UNREADABLE,
    ),
    "non-numeric-schema-version": (
        _editing("UPDATE index_meta SET value = ? WHERE key = ?", ("x", "schema_version")),
        EXPECT_UNREADABLE,
    ),
    "bad-blob-length": (_editing("UPDATE chunks SET embedding = x'0102'"), EXPECT_UNREADABLE),
    "non-finite-blob": (
        _editing("UPDATE chunks SET embedding = ?", (_NAN_BLOB,)),
        EXPECT_UNREADABLE,
    ),
    "bad-row-type": (_editing("UPDATE chunks SET chunk_index = 'abc'"), EXPECT_UNREADABLE),
    "blob-chunk-id": (_editing("UPDATE chunks SET id = x'6162'"), EXPECT_UNREADABLE),
    "blob-chunk-text": (_editing("UPDATE chunks SET text = x'6162'"), EXPECT_UNREADABLE),
    "real-page": (_editing("UPDATE chunks SET page = 2.5"), EXPECT_UNREADABLE),
    "real-chunk-index": (_editing("UPDATE chunks SET chunk_index = 2.5"), EXPECT_UNREADABLE),
    "negative-chunk-index": (_editing("UPDATE chunks SET chunk_index = -1"), EXPECT_UNREADABLE),
    "unknown-schema-version": (
        _editing("UPDATE index_meta SET value = ? WHERE key = ?", ("99", "schema_version")),
        EXPECT_FORMAT,
    ),
    "empty-index": (_b_empty_index, EXPECT_EMPTY),
    "unknown-schema-and-missing-chunks-table": (_b_future_format, EXPECT_FORMAT),
}


@pytest.mark.parametrize("case", list(_UNREADABLE_CASES))
def test_open_store_refusals(
    case: str, index_dir: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    build, message = _UNREADABLE_CASES[case]
    build(index_dir)
    caplog.set_level(logging.INFO, logger="agentic_rag.store")

    with pytest.raises(RetrievalIndexError) as exc_info:
        open_store(index_dir, _META)

    assert str(exc_info.value) == message
    assert str(tmp_path) not in str(exc_info.value)
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1  # one WARNING per refusal
    assert not [r for r in caplog.records if r.levelno == logging.INFO]
    assert str(tmp_path) not in caplog.text
    assert _SECRET not in caplog.text


@pytest.mark.parametrize(
    ("expected", "message"),
    [
        (IndexMetadata("other-model", _DIM, 1000, 200), EXPECT_MODEL),
        (IndexMetadata("fake-embedder", 128, 1000, 200), EXPECT_DIMENSION),
        (IndexMetadata("fake-embedder", _DIM, 500, 100), EXPECT_CHUNK_SETTINGS),
        (IndexMetadata("fake-embedder", _DIM, 1000, 100), EXPECT_CHUNK_SETTINGS),
        (
            IndexMetadata("fake-embedder", _DIM, 1000, 200, schema_version=SCHEMA_VERSION + 1),
            EXPECT_FORMAT,
        ),
    ],
    ids=["model", "dimension", "chunk-size", "chunk-overlap", "expected-schema"],
)
def test_open_store_refuses_settings_mismatch(
    expected: IndexMetadata,
    message: str,
    index_dir: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _build_index(index_dir)
    caplog.set_level(logging.INFO, logger="agentic_rag.store")

    with pytest.raises(RetrievalIndexError) as exc_info:
        open_store(index_dir, expected)

    assert str(exc_info.value) == message
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1
    assert _SECRET not in caplog.text


def test_empty_index_is_reported_before_a_settings_mismatch(index_dir: Path) -> None:
    _b_empty_index(index_dir)
    with pytest.raises(RetrievalIndexError) as exc_info:
        open_store(index_dir, IndexMetadata("other-model", _DIM, 1000, 200))
    assert str(exc_info.value) == EXPECT_EMPTY


def test_settings_are_checked_before_any_row_is_read(index_dir: Path) -> None:
    # A corrupt embedding is only found when rows are read; a model mismatch must win.
    _editing("UPDATE chunks SET embedding = x'0102'")(index_dir)
    with pytest.raises(RetrievalIndexError) as exc_info:
        open_store(index_dir, IndexMetadata("other-model", _DIM, 1000, 200))
    assert str(exc_info.value) == EXPECT_MODEL


def test_model_mismatch_is_reported_before_dimension_and_chunk_settings(index_dir: Path) -> None:
    _build_index(index_dir)
    with pytest.raises(RetrievalIndexError) as exc_info:
        open_store(index_dir, IndexMetadata("other-model", 128, 500, 100))
    assert str(exc_info.value) == EXPECT_MODEL

    with pytest.raises(RetrievalIndexError) as exc_info:
        open_store(index_dir, IndexMetadata("fake-embedder", 128, 500, 100))
    assert str(exc_info.value) == EXPECT_DIMENSION


def test_unknown_schema_is_reported_before_a_settings_mismatch(index_dir: Path) -> None:
    _editing("UPDATE index_meta SET value = '99' WHERE key = 'schema_version'")(index_dir)
    with pytest.raises(RetrievalIndexError) as exc_info:
        open_store(index_dir, IndexMetadata("other-model", _DIM, 1000, 200))
    assert str(exc_info.value) == EXPECT_FORMAT


def test_query_non_finite_vector_on_empty_store_raises(store: VectorStore) -> None:
    with pytest.raises(ValueError):  # same on every store kind, empty or not
        store.query([float("nan")] + [0.0] * (_DIM - 1), top_k=1)


def test_open_store_success_logs_one_info_and_no_text(
    index_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _build_index(index_dir)
    caplog.set_level(logging.INFO, logger="agentic_rag.store")
    open_store(index_dir, _META)
    assert [r.levelno for r in caplog.records] == [logging.INFO]
    message = caplog.records[0].getMessage()
    assert "with 1 chunks" in message  # the chunk count
    assert "fake-embedder" in message  # the embedding model name
    assert _SECRET not in caplog.text


# --- create_store: replace and refusal (requirements 12 and 13) ---


def test_replace_true_leaves_only_the_new_data(index_dir: Path) -> None:
    embedder = FakeEmbedder(_DIM)
    ws = create_store(index_dir, _META)
    ws.add([_chunk("old", "old text")], embedder.embed(["old text"]))
    ws.save()

    ws2 = create_store(index_dir, _META, replace=True)
    ws2.add([_chunk("new", "new text")], embedder.embed(["new text"]))
    ws2.save()

    rs = open_store(index_dir, _META)
    assert rs.count() == 1
    assert [h.chunk.id for h in rs.query(embedder.embed(["old"])[0], top_k=5)] == ["new"]


def test_replace_true_on_an_empty_or_new_folder_works(index_dir: Path) -> None:
    create_store(index_dir, _META, replace=True).save()  # folder does not exist yet
    create_store(index_dir, _META, replace=True)  # folder holds an (empty) index


def test_replace_false_refused_on_existing_index(index_dir: Path) -> None:
    _build_index(index_dir)
    before = (index_dir / INDEX_DB_NAME).read_bytes()
    with pytest.raises(RetrievalIndexError) as exc_info:
        create_store(index_dir, _META)
    assert str(exc_info.value) == "the index already exists"
    assert (index_dir / INDEX_DB_NAME).read_bytes() == before


@pytest.mark.parametrize("other", ["keep_me.txt", "subfolder"])
def test_replace_true_refused_when_other_files_present_and_deletes_nothing(
    other: str, index_dir: Path
) -> None:
    _build_index(index_dir)
    (index_dir / INDEX_JOURNAL_NAME).write_bytes(b"journal")
    target = index_dir / other
    if other == "subfolder":
        target.mkdir()
        (target / "inner.txt").write_text("inner", encoding="utf-8")
    else:
        target.write_text("important", encoding="utf-8")
    db_bytes = (index_dir / INDEX_DB_NAME).read_bytes()

    with pytest.raises(RetrievalIndexError) as exc_info:
        create_store(index_dir, _META, replace=True)

    assert str(exc_info.value) == "the index folder contains other files"
    assert (index_dir / INDEX_DB_NAME).read_bytes() == db_bytes
    assert (index_dir / INDEX_JOURNAL_NAME).read_bytes() == b"journal"
    assert target.exists()
    if other == "keep_me.txt":
        assert target.read_text(encoding="utf-8") == "important"
    else:
        assert (target / "inner.txt").read_text(encoding="utf-8") == "inner"


def test_failed_delete_keeps_the_old_index(
    index_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _build_index(index_dir)
    (index_dir / INDEX_JOURNAL_NAME).write_bytes(b"journal")
    real_unlink = Path.unlink

    def locked_unlink(self: Path, *args: Any, **kwargs: Any) -> None:
        if self.name == INDEX_JOURNAL_NAME:
            raise PermissionError(f"locked: {self}")
        real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", locked_unlink)

    with pytest.raises(RetrievalIndexError) as exc_info:
        create_store(index_dir, _META, replace=True)

    assert str(index_dir) not in str(exc_info.value)
    assert (index_dir / INDEX_DB_NAME).exists()  # the journal goes first, the index file last
    monkeypatch.undo()
    (index_dir / INDEX_JOURNAL_NAME).unlink()
    assert open_store(index_dir, _META).count() == 1


def test_create_store_on_a_file_raises_without_path(tmp_path: Path) -> None:
    not_a_folder = tmp_path / "file.txt"
    not_a_folder.write_text("x", encoding="utf-8")
    for replace in (False, True):
        with pytest.raises(RetrievalIndexError) as exc_info:
            create_store(not_a_folder, _META, replace=replace)
        assert str(tmp_path) not in str(exc_info.value)
    assert not_a_folder.read_text(encoding="utf-8") == "x"


# --- Static scan (requirement 11) and outside files ---


def test_store_source_has_no_forbidden_calls_or_imports() -> None:
    tree = ast.parse(_STORE_SRC.read_text(encoding="utf-8"))
    forbidden_modules = {"pickle", "cPickle", "dill", "marshal", "yaml", "shelve", "subprocess"}
    forbidden_modules |= {"shutil"}  # no recursive delete helper is needed or allowed
    forbidden_calls = {"eval", "exec", "compile", "__import__"}
    forbidden_attrs = {"rmtree", "system", "popen", "loads"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_modules, alias.name
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] not in forbidden_modules, node.module
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                assert func.id not in forbidden_calls, func.id
            elif isinstance(func, ast.Attribute):
                assert func.attr not in forbidden_attrs, func.attr
                if isinstance(func.value, ast.Name):
                    assert (func.value.id, func.attr) not in {
                        ("marshal", "load"),
                        ("yaml", "load"),
                        ("pickle", "load"),
                    }


def test_store_does_not_import_embeddings_or_config() -> None:
    tree = ast.parse(_STORE_SRC.read_text(encoding="utf-8"))
    imported = {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert not {m for m in imported if m.endswith(("embeddings", "config"))}


def test_corpus_and_outside_file_unchanged_by_store_operations(
    corpus: Corpus, index_dir: Path
) -> None:
    def outside_index() -> dict[str, bytes]:
        return {k: v for k, v in corpus.snapshot().items() if not k.startswith("index")}

    before = outside_index()
    embedder = FakeEmbedder(_DIM)

    ws = create_store(index_dir, _META)
    ws.add([_chunk("c1", "hello")], embedder.embed(["hello"]))
    ws.save()
    open_store(index_dir, _META).query(embedder.embed(["hello"])[0], top_k=1)
    ws2 = create_store(index_dir, _META, replace=True)
    ws2.add([_chunk("c2", "again")], embedder.embed(["again"]))
    ws2.save()
    open_store(index_dir, _META)

    assert outside_index() == before
    assert corpus.outside.read_text(encoding="utf-8") == "TOP SECRET"
