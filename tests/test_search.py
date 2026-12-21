"""Tests for agentic_rag.retrieval.search."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import pytest

from agentic_rag.errors import EmbeddingError, RetrievalIndexError
from agentic_rag.models import Chunk, SearchHit
from agentic_rag.retrieval.search import search
from agentic_rag.store import IndexMetadata
from tests.conftest import Corpus
from tests.fakes import FakeEmbedder, InMemoryVectorStore
from tests.helpers import build_index


def test_search_budget_query_returns_budget_chunk(corpus: Corpus) -> None:
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder)
    embedder.calls.clear()

    hits = search("budget q2 catering", embedder, store, top_k=3)

    assert hits
    assert hits[0].chunk.source == "budget-q2.txt"
    assert len(embedder.calls) == 1
    assert list(embedder.calls[0]) == ["budget q2 catering"]


def test_search_min_score_above_all_returns_empty(corpus: Corpus) -> None:
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder)

    hits = search("budget", embedder, store, top_k=5, min_score=2.0)

    assert hits == []


def test_search_ties_ordered_by_chunk_id() -> None:
    embedder = FakeEmbedder(dimension=4)
    meta = IndexMetadata("fake-embedder", 4, 200, 20)
    store = InMemoryVectorStore(meta)
    vec = embedder.embed(["same"])[0]
    c_b = Chunk(id="b-id", source="b.txt", page=None, index=0, text="same")
    c_a = Chunk(id="a-id", source="a.txt", page=None, index=0, text="same")
    store.add([c_b, c_a], [vec, vec])

    hits = search("same", embedder, store, top_k=5)

    assert [h.chunk.id for h in hits] == ["a-id", "b-id"]


def test_search_top_k_cap_and_larger_than_count(corpus: Corpus) -> None:
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder)
    total = store.count()
    assert total > 2

    capped = search("budget", embedder, store, top_k=2)
    assert len(capped) == 2

    all_hits = search("budget", embedder, store, top_k=total + 10)
    assert len(all_hits) == total


def test_search_min_score_boundary_keeps_equal_drops_lower() -> None:
    meta = IndexMetadata("fake-embedder", 4, 200, 20)
    store = InMemoryVectorStore(meta)
    c1 = Chunk(id="c1", source="a.txt", page=None, index=0, text="alpha")
    c2 = Chunk(id="c2", source="b.txt", page=None, index=0, text="beta")
    store.add([c1, c2], [[1.0, 0.0, 0.0, 0.0], [0.5, 0.8660254, 0.0, 0.0]])

    class _ExactQueryEmbedder(FakeEmbedder):
        def embed(self, texts: Sequence[str]) -> list[list[float]]:
            self.calls.append(tuple(texts))
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    q_embedder = _ExactQueryEmbedder(dimension=4)

    # Take the boundary from the store's own score: c2's vector is not exactly unit length, so a
    # hand-typed 0.5 would not be equal to it and the test would never exercise ">=".
    unfiltered = search("alpha", q_embedder, store, top_k=5)
    assert [h.chunk.id for h in unfiltered] == ["c1", "c2"]
    boundary = unfiltered[1].score

    at_boundary = search("alpha", q_embedder, store, top_k=5, min_score=boundary)
    assert [h.chunk.id for h in at_boundary] == ["c1", "c2"]  # equal is kept

    above_boundary = search("alpha", q_embedder, store, top_k=5, min_score=boundary + 1e-9)
    assert [h.chunk.id for h in above_boundary] == ["c1"]  # lower is dropped


def test_search_nan_min_score_is_rejected_before_embedding() -> None:
    embedder = FakeEmbedder(dimension=4)
    store = InMemoryVectorStore(IndexMetadata("fake-embedder", 4, 200, 20))

    with pytest.raises(ValueError, match="NaN"):
        search("alpha", embedder, store, top_k=3, min_score=float("nan"))
    assert embedder.calls == []


@pytest.mark.parametrize("vector_count", [0, 2])
def test_search_embedder_returning_wrong_vector_count_raises_embedding_error(
    vector_count: int,
) -> None:
    class _WrongCountEmbedder(FakeEmbedder):
        def embed(self, texts: Sequence[str]) -> list[list[float]]:
            self.calls.append(tuple(texts))
            return [[1.0, 0.0, 0.0, 0.0] for _ in range(vector_count)]

    embedder = _WrongCountEmbedder(dimension=4)
    store = InMemoryVectorStore(IndexMetadata("fake-embedder", 4, 200, 20))

    with pytest.raises(EmbeddingError, match="unexpected number of vectors"):
        search("alpha", embedder, store, top_k=3)


@pytest.mark.parametrize("bad_query", ["", "   ", "\n\t"])
def test_search_blank_query_raises_value_error(corpus: Corpus, bad_query: str) -> None:
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder)
    embedder.calls.clear()

    with pytest.raises(ValueError):
        search(bad_query, embedder, store, top_k=3)

    assert embedder.calls == []


def test_search_top_k_zero_raises_value_error(corpus: Corpus) -> None:
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder)
    embedder.calls.clear()

    with pytest.raises(ValueError):
        search("budget", embedder, store, top_k=0)

    assert embedder.calls == []


def test_search_model_mismatch_raises_index_error(corpus: Corpus) -> None:
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder)
    other = FakeEmbedder()
    other.model_name = "other-model"

    with pytest.raises(RetrievalIndexError, match="different embedding model"):
        search("budget", other, store, top_k=3)

    assert other.calls == []


def test_search_propagates_embedding_error(corpus: Corpus) -> None:
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder)

    class _FailingEmbedder(FakeEmbedder):
        def embed(self, texts: Sequence[str]) -> list[list[float]]:
            raise EmbeddingError("boom")

    with pytest.raises(EmbeddingError, match="boom"):
        search("budget", _FailingEmbedder(), store, top_k=3)


def test_search_wrong_vector_size_raises_index_error(corpus: Corpus) -> None:
    embedder = FakeEmbedder(dimension=64)
    store = build_index(corpus.root, embedder)
    wrong_dim = FakeEmbedder(dimension=32)

    with pytest.raises(RetrievalIndexError):
        search("budget", wrong_dim, store, top_k=3)


def test_search_works_with_read_only_store_stub() -> None:
    class _ReadOnlyStore:
        metadata = IndexMetadata("fake-embedder", 4, 200, 20)

        def query(self, vector: list[float], top_k: int) -> list[SearchHit]:
            return [SearchHit(Chunk(id="c1", source="a.txt", page=None, index=0, text="hi"), 0.9)]

        def count(self) -> int:
            return 1

    hits = search("hi", FakeEmbedder(dimension=4), _ReadOnlyStore(), top_k=1)
    assert len(hits) == 1
    assert hits[0].chunk.id == "c1"


def test_search_does_not_log_query_or_passage_text(
    corpus: Corpus, caplog: pytest.LogCaptureFixture
) -> None:
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder)
    secret_query = "super-secret-query-token-xyz"

    with caplog.at_level(logging.DEBUG, logger="agentic_rag.retrieval.search"):
        search(secret_query, embedder, store, top_k=2)

    assert caplog.records
    for record in caplog.records:
        msg = record.getMessage()
        assert secret_query not in msg
        assert "catering" not in msg.lower()
