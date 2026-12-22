"""Tests for agentic_rag.retrieval.citations."""

from __future__ import annotations

import time

import pytest

from agentic_rag.models import Chunk, SearchHit
from agentic_rag.retrieval.citations import CitationLog, CitedRef, find_cited_refs


def _hit(
    chunk_id: str,
    source: str,
    score: float,
    *,
    page: int | None = None,
    index: int = 0,
) -> SearchHit:
    return SearchHit(
        chunk=Chunk(id=chunk_id, source=source, page=page, index=index, text="body"),
        score=score,
    )


def test_cite_chunk_for_retrieved_chunk() -> None:
    log = CitationLog()
    log.record([_hit("c1", "notes.txt", 0.8, page=2)])

    cit = log.cite_chunk("c1")
    assert cit.chunk_id == "c1"
    assert cit.source == "notes.txt"
    assert cit.page == 2


def test_cite_source_picks_highest_score_with_and_without_page() -> None:
    log = CitationLog()
    log.record(
        [
            _hit("c1", "doc.pdf", 0.5, page=1, index=0),
            _hit("c2", "doc.pdf", 0.9, page=2, index=1),
            _hit("c3", "doc.pdf", 0.7, page=1, index=2),
        ]
    )

    assert log.cite_source("doc.pdf").chunk_id == "c2"
    assert log.cite_source("doc.pdf", page=1).chunk_id == "c3"


def test_cite_refuses_unknown_and_after_reset() -> None:
    log = CitationLog()
    log.record([_hit("c1", "notes.txt", 0.8, page=1)])

    with pytest.raises(ValueError, match="citation refused") as exc_info:
        log.cite_chunk("missing-id")
    assert "missing-id" not in str(exc_info.value)

    with pytest.raises(ValueError, match="citation refused") as exc_info2:
        log.cite_source("secret-other-file.txt")
    assert "secret-other-file.txt" not in str(exc_info2.value)

    with pytest.raises(ValueError, match="citation refused"):
        log.cite_source("notes.txt", page=99)

    log.reset()
    assert len(log) == 0
    with pytest.raises(ValueError, match="citation refused"):
        log.cite_chunk("c1")
    # A source retrieved before reset() belongs to another run, so it is refused too.
    with pytest.raises(ValueError, match="citation refused"):
        log.cite_source("notes.txt")
    with pytest.raises(ValueError, match="citation refused"):
        log.cite_source("notes.txt", page=1)
    assert log.citations() == ()


def test_record_dedupes_keeps_best_score_and_first_retrieved_order() -> None:
    log = CitationLog()
    log.record([_hit("c1", "a.txt", 0.4), _hit("c2", "b.txt", 0.6)])
    log.record([_hit("c2", "b.txt", 0.9), _hit("c1", "a.txt", 0.2), _hit("c3", "c.txt", 0.5)])

    assert len(log) == 3
    assert [c.chunk_id for c in log.citations()] == ["c1", "c2", "c3"]


def test_record_keeps_highest_score_observed_through_cite_source() -> None:
    # Citation has no score, so the kept score is observed via cite_source's "best chunk" choice.
    # c1 competes with c2 (0.5): a later higher score must win, a later lower one must not undo it.
    raised = CitationLog()
    raised.record([_hit("c1", "x.txt", 0.3, index=0), _hit("c2", "x.txt", 0.5, index=1)])
    assert raised.cite_source("x.txt").chunk_id == "c2"
    raised.record([_hit("c1", "x.txt", 0.9, index=0)])  # higher score replaces 0.3
    assert raised.cite_source("x.txt").chunk_id == "c1"
    raised.record([_hit("c1", "x.txt", 0.1, index=0)])  # lower score must not replace 0.9
    assert raised.cite_source("x.txt").chunk_id == "c1"

    # Low-score duplicate arriving first, then the better one in a later search.
    low_first = CitationLog()
    low_first.record([_hit("c1", "x.txt", 0.1, index=0), _hit("c2", "x.txt", 0.5, index=1)])
    low_first.record([_hit("c1", "x.txt", 0.8, index=0)])
    assert low_first.cite_source("x.txt").chunk_id == "c1"
    assert [c.chunk_id for c in low_first.citations()] == ["c1", "c2"]  # first-seen order kept


def test_cite_source_matches_full_long_source_name() -> None:
    long_source = "x" * 250 + ".txt"
    log = CitationLog()
    log.record([_hit("c1", long_source, 0.7)])

    cit = log.cite_source(long_source)
    assert cit.source == long_source

    with pytest.raises(ValueError, match="citation refused"):
        log.cite_source(long_source[:200])


def test_find_cited_refs_extracts_ordered_unique_refs() -> None:
    answer = (
        "See [budget-q2.txt, page 3] and [reading-list.md]. "
        "Repeat [budget-q2.txt, page 3]. Ignore [1] and [TODO]. "
        "Also check [archive/old notes.txt, page 2] and [notes.pdf]."
    )
    assert find_cited_refs(answer) == (
        CitedRef(source="budget-q2.txt", page=3),
        CitedRef(source="reading-list.md", page=None),
        CitedRef(source="archive/old notes.txt", page=2),
        CitedRef(source="notes.pdf", page=None),
    )


def test_find_cited_refs_no_citations_returns_empty() -> None:
    assert find_cited_refs("Plain answer with [1], [2], and [TBD] only.") == ()


def test_find_cited_refs_nested_bracket_points_at_the_inner_name() -> None:
    assert find_cited_refs("see [note [budget-q2.txt]") == (
        CitedRef(source="budget-q2.txt", page=None),
    )
    assert find_cited_refs("[a [b.txt]") == (CitedRef(source="b.txt", page=None),)


def test_find_cited_refs_hostile_input_is_linear_and_never_raises() -> None:
    started = time.perf_counter()
    assert find_cited_refs("[" * 100_000) == ()
    assert find_cited_refs("[x.tx" * 20_000) == ()
    assert find_cited_refs("[" + "a" * 100_000) == ()
    assert find_cited_refs("[a.txt, page " + "9" * 5000 + "]") == ()
    assert time.perf_counter() - started < 2.0


def test_find_cited_refs_accepts_copied_label_and_ignores_extension_case() -> None:
    assert find_cited_refs("[budget.txt, page 3, chunk 0] [notes.md, chunk 2] [REPORT.PDF]") == (
        CitedRef(source="budget.txt", page=3),
        CitedRef(source="notes.md", page=None),
        CitedRef(source="REPORT.PDF", page=None),
    )


def test_find_cited_refs_tolerates_spaces_inside_brackets() -> None:
    assert find_cited_refs("[budget.txt , page 3 ]") == (CitedRef(source="budget.txt", page=3),)


def test_find_cited_refs_ignores_names_without_a_known_extension_and_newlines() -> None:
    assert find_cited_refs("[budget] [notes.docx] [a\nb.txt]") == ()


def test_was_retrieved_page_given_but_hit_has_no_page() -> None:
    log = CitationLog()
    log.record([_hit("c1", "notes.txt", 0.8, page=None)])
    assert log.was_retrieved("notes.txt")
    assert not log.was_retrieved("notes.txt", page=1)


def test_was_retrieved_checks_source_page_and_empty_log() -> None:
    log = CitationLog()
    assert not log.was_retrieved("notes.txt")

    log.record([_hit("c1", "notes.txt", 0.8, page=2)])
    assert log.was_retrieved("notes.txt")
    assert log.was_retrieved("notes.txt", page=2)
    assert not log.was_retrieved("notes.txt", page=99)
    assert not log.was_retrieved("other.txt")


@pytest.mark.parametrize(
    ("answer", "source", "page"),
    [
        ("\u3010budget-q2.txt\u3011", "budget-q2.txt", None),
        ("\u3010budget-q2.txt, chunk 0\u3011", "budget-q2.txt", None),
        ("\u3010handbook.pdf, page 1\u3011", "handbook.pdf", 1),
        ("[\u200binjected.txt]", "injected.txt", None),
        ("[budget\u2011q2.txt]", "budget-q2.txt", None),
        ("[\u3010draft\u3011notes.pdf]", "\u3010draft\u3011notes.pdf", None),
        ("[\u3010draft\u3011notes.pdf, page 2]", "\u3010draft\u3011notes.pdf", 2),
    ],
)
def test_find_cited_refs_reads_model_citation_variants(
    answer: str, source: str, page: int | None
) -> None:
    assert find_cited_refs(answer) == (CitedRef(source, page),)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("[a.md, b.md]", [("a.md", None), ("b.md", None)]),
        ("[a.md; b.txt]", [("a.md", None), ("b.txt", None)]),
        ("\u3010a.md, b.md\u3011", [("a.md", None), ("b.md", None)]),
        ("[a.md, chunk 0, chunk 1, chunk 3, b.md, chunk 0]", [("a.md", None), ("b.md", None)]),
        ("[a.pdf, page 1, b.pdf, page 2, chunk 0]", [("a.pdf", 1), ("b.pdf", 2)]),
        ("[a.md, chunk 0, chunk 1]", [("a.md", None)]),
        # A comma that does not follow a known extension is part of the file name.
        ("[notes, final.pdf, page 2]", [("notes, final.pdf", 2)]),
        ("[notes, final.pdf, b.md]", [("notes, final.pdf", None), ("b.md", None)]),
        # An unreadable outer bracket must not hide the citation inside it.
        ("[see \u3010a.txt\u3011]", [("a.txt", None)]),
    ],
)
def test_find_cited_refs_reads_several_sources_in_one_bracket(
    answer: str, expected: list[tuple[str, int | None]]
) -> None:
    assert find_cited_refs(answer) == tuple(CitedRef(source, page) for source, page in expected)


def test_find_cited_refs_hostile_multi_source_input_is_fast() -> None:
    started = time.perf_counter()
    assert len(find_cited_refs("[" + "a.md, " * 20_000 + "b.md]")) == 2
    assert find_cited_refs("[a.md" + ", chunk 1" * 20_000) == ()
    assert find_cited_refs("[a.md" + " " * 100_000 + "x]") == ()
    assert time.perf_counter() - started < 2.0
