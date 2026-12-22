"""Validation tests for docs/question-set.json against the throwaway corpus fixture."""

from __future__ import annotations

import json
import re
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

from agentic_rag.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from agentic_rag.retrieval.search import search
from tests.conftest import Corpus
from tests.fakes import FakeEmbedder
from tests.helpers import build_index

QUESTION_SET_PATH = Path(__file__).resolve().parent.parent / "docs" / "question-set.json"
VALID_KINDS = frozenset({"no-search", "single-search", "needs-rewrite", "unanswerable"})
REQUIRED_FIELDS = frozenset(
    {"id", "question", "kind", "expected_source", "expected_phrases", "why"}
)
EXTRA_ALLOWED_SOURCES = frozenset({"handbook.pdf"})
KINDS_WITH_SOURCE = ("single-search", "needs-rewrite")

# Fragments that each fairness rule of spec 24 requirement 7 must contain (case-insensitive).
REQUIRED_RULE_FRAGMENTS: tuple[str, ...] = (
    "same questions",
    "fixed here before either mode",
    "worded to favor",
    "answerable by a reasonable rewrite",
    "no support anywhere",
    "handbook.pdf so that a page citation",
)

# A reasonable rewrite for each needs-rewrite question: it uses the document's own words but
# does not contain the answer. The test proves the rewrite makes the expected source the top hit
# (with the deterministic fake embedder, so this is a lexical proxy) while the literal question
# does not.
REWRITES: dict[str, str] = {
    "Q-05": "annual team offsite dates location",
    "Q-06": "team reading list books papers",
}

# Distinctive terms of each unanswerable question: none may occur in any sample document.
UNANSWERABLE_TERMS: dict[str, tuple[str, ...]] = {
    "Q-07": ("dental", "vision", "insurance"),
    "Q-08": ("hackathon",),
}


def _load() -> dict[str, Any]:
    data = json.loads(QUESTION_SET_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _fixture_sources(corpus: Corpus) -> dict[str, Path]:
    return {p.relative_to(corpus.root).as_posix(): p for p in corpus.root.rglob("*") if p.is_file()}


def test_question_set_schema_and_fixture_grounding(corpus: Corpus) -> None:
    """The file parses, every record is well formed, and phrases occur in the fixture text."""
    data = _load()

    assert data["status"] in {"draft", "reviewed"}
    if data["status"] == "draft":
        assert data["reviewed_on"] is None, "a draft set must have reviewed_on = null"
    else:
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(data["reviewed_on"])), (
            "a reviewed set needs reviewed_on as YYYY-MM-DD"
        )
    assert isinstance(data["fairness_rules"], list)

    questions = data["questions"]
    assert isinstance(questions, list) and len(questions) >= 8

    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids)), "question ids must be unique"

    fixture_sources = _fixture_sources(corpus)
    allowed_sources = set(fixture_sources) | EXTRA_ALLOWED_SOURCES

    kind_counts: Counter[str] = Counter()
    excluded_pdf: list[str] = []

    for q in questions:
        assert set(q.keys()) >= REQUIRED_FIELDS, f"{q.get('id')}: missing required fields"
        assert re.fullmatch(r"Q-\d{2}", q["id"]), f"{q['id']}: id must look like Q-01"
        assert isinstance(q["question"], str) and q["question"].strip(), f"{q['id']}: question"
        assert isinstance(q["why"], str) and q["why"].strip(), f"{q['id']}: why is empty"
        assert q["kind"] in VALID_KINDS, f"{q['id']}: invalid kind {q['kind']!r}"
        kind_counts[q["kind"]] += 1

        phrases = q["expected_phrases"]
        assert isinstance(phrases, list)
        assert all(isinstance(p, str) and p.strip() for p in phrases), (
            f"{q['id']}: expected_phrases must be non-empty strings"
        )

        src = q["expected_source"]
        if q["kind"] == "no-search":
            assert src is None and phrases == [], f"{q['id']}: no-search has no source or phrases"
        elif q["kind"] == "unanswerable":
            assert src is None, f"{q['id']}: unanswerable must have expected_source=null"
        elif q["kind"] in KINDS_WITH_SOURCE:
            assert phrases, f"{q['id']}: an answerable question needs expected_phrases"
            assert isinstance(src, str) and src in allowed_sources, (
                f"{q['id']}: unknown expected_source {src!r}"
            )
            assert not src.startswith("archive/"), f"{q['id']}: must not depend on archive/"
            if src == "handbook.pdf":
                # Unverified offline: the fixture has no PDF text, so the user confirms these
                # phrases, the page and the absence of the unanswerable topics during review.
                assert q["kind"] == "single-search", (
                    f"{q['id']}: PDF question must be single-search"
                )
                excluded_pdf.append(q["id"])
            else:
                text = fixture_sources[src].read_text(encoding="utf-8").lower()
                for phrase in phrases:
                    assert phrase.lower() in text, (
                        f"{q['id']}: phrase {phrase!r} not found in fixture {src!r}"
                    )

    for kind in VALID_KINDS:
        assert kind_counts[kind] >= 2, f"kind {kind!r} needs at least 2 questions"

    # handbook.pdf has no fixture text, so these records skip the phrase check: flag them.
    assert excluded_pdf, "expected at least one single-search question targeting handbook.pdf"
    warnings.warn(
        f"phrase check skipped for handbook.pdf questions: {', '.join(excluded_pdf)}",
        stacklevel=1,
    )


def test_fairness_rules_cover_the_spec() -> None:
    """The fairness rules written in the file include every rule of spec requirement 7."""
    rules = " ".join(_load()["fairness_rules"]).lower()
    for fragment in REQUIRED_RULE_FRAGMENTS:
        assert fragment in rules, f"fairness_rules lacks a rule containing {fragment!r}"


def test_unanswerable_questions_have_no_support_in_corpus(corpus: Corpus) -> None:
    """No distinctive term of an unanswerable question occurs in any sample document."""
    unanswerable = [q for q in _load()["questions"] if q["kind"] == "unanswerable"]
    assert {q["id"] for q in unanswerable} == set(UNANSWERABLE_TERMS), (
        "every unanswerable question needs an entry in UNANSWERABLE_TERMS"
    )
    corpus_text = " ".join(
        p.read_text(encoding="utf-8", errors="ignore").lower()
        for p in _fixture_sources(corpus).values()
        if p.suffix in {".txt", ".md"}
    )
    for question in unanswerable:
        for term in UNANSWERABLE_TERMS[question["id"]]:
            assert term in question["question"].lower(), f"{question['id']}: term {term!r}"
            assert term not in corpus_text, f"{question['id']}: {term!r} occurs in the corpus"


def test_needs_rewrite_questions_are_answerable_by_a_rewrite(corpus: Corpus) -> None:
    """The literal question misses the expected source; a reasonable rewrite hits it."""
    rewrite_questions = [q for q in _load()["questions"] if q["kind"] == "needs-rewrite"]
    assert {q["id"] for q in rewrite_questions} == set(REWRITES), (
        "every needs-rewrite question needs an entry in REWRITES"
    )

    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder, DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP)

    def top_source(query: str) -> str | None:
        hits = search(query, embedder, store, top_k=1)
        return hits[0].chunk.source if hits else None

    for question in rewrite_questions:
        rewrite = REWRITES[question["id"]]
        assert not any(p.lower() in rewrite.lower() for p in question["expected_phrases"]), (
            f"{question['id']}: the rewrite must not contain the answer"
        )
        assert top_source(question["question"]) != question["expected_source"], (
            f"{question['id']}: the literal question already retrieves its source"
        )
        assert top_source(rewrite) == question["expected_source"], (
            f"{question['id']}: the rewrite does not retrieve its source"
        )
