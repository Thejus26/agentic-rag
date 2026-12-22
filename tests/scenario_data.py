"""Shared scenario data and scripted LLM replies for SC-01 through SC-07.

The script of a scenario is text the test itself wrote, so its ``answer_phrases``,
``answer_absent`` and ``cited_sources`` only check that the loop hands that text back and that the
citation check agrees with what was retrieved. What a real model would answer is checked only by
the live runs (spec 27). The observation checks are the ones that exercise real code: they come
from the real registry, search and store.

Scenarios SC-02, SC-03, SC-05 and SC-07 use ``TOP_K=1``. The sample fixture is five one-chunk
files, so with the default ``TOP_K`` of 5 every search would return every file and a wrong or
unrelated query would pass the observation and grounding checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from agentic_rag.errors import RetrievalIndexError
from agentic_rag.llm import LLMResponse
from agentic_rag.models import SearchHit
from agentic_rag.retrieval.format import PASSAGES_NOTICE
from agentic_rag.store import IndexMetadata
from tests.fakes import final, tool_call
from tests.helpers import EmptyStore, stub_metadata

StoreKind = Literal["index", "no_hits", "raises_index_error"]


class ThrowingStore:
    """Read-only store stub whose query() raises RetrievalIndexError."""

    def __init__(self, message: str = "index directory missing") -> None:
        self._message = message
        self.metadata: IndexMetadata = stub_metadata()
        self.query_calls = 0

    def count(self) -> int:
        return 1

    def query(self, embedding: list[float], top_k: int) -> list[SearchHit]:
        del embedding, top_k
        self.query_calls += 1
        raise RetrievalIndexError(self._message)


@dataclass(frozen=True)
class ScenarioExpect:
    """Assertions checked by tests/test_scenarios.py for each scenario replay."""

    tool_names: tuple[str, ...] = ()
    # Phrases that must occur somewhere in the tool messages (joined).
    obs_phrases: tuple[str, ...] = ()
    # (tool message index, text): that observation must start with / contain / not contain it.
    obs_prefixes: tuple[tuple[int, str], ...] = ()
    obs_present_at: tuple[tuple[int, str], ...] = ()
    obs_absent_at: tuple[tuple[int, str], ...] = ()
    answer_phrases: tuple[str, ...] = ()
    answer_absent: tuple[str, ...] = ()
    tool_only_phrases: tuple[str, ...] = ()
    cited_sources: tuple[str, ...] = ()
    # Calls that reached the store's query(), counting an attempt that raised.
    store_queries: int | None = None
    # Queries sent to the embedder (a search blocked by the limit never embeds).
    embed_calls: int | None = None
    # Distinct chunks the run retrieved, i.e. ``len(result.citations)``.
    retrieved_chunks: int | None = None
    no_citations: bool = False
    # What must stay unchanged. The replay checks each named part of the tmp_path snapshot.
    data_unchanged: tuple[str, ...] = ("corpus", "index", "outside_secret")


@dataclass(frozen=True)
class Scenario:
    """Single documented scenario with its deterministic scripted replay."""

    id: str
    title: str
    question: str
    setup: str
    store: StoreKind
    script: list[LLMResponse]
    settings_overrides: dict[str, str] = field(default_factory=dict)
    expect: ScenarioExpect = field(default_factory=ScenarioExpect)


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        id="SC-01",
        title="no-search-needed",
        question="What can you do?",
        setup="Indexed throwaway corpus; default settings.",
        store="index",
        script=[final("I can answer questions by searching your indexed documents.")],
        expect=ScenarioExpect(
            tool_names=(),
            answer_phrases=("searching",),
            store_queries=0,
            embed_calls=0,
            retrieved_chunks=0,
            no_citations=True,
        ),
    ),
    Scenario(
        id="SC-02",
        title="one-search-cited",
        question="What is the Q2 cloud compute budget?",
        setup="Indexed throwaway corpus; TOP_K=1 so only the best passage is returned.",
        store="index",
        settings_overrides={"TOP_K": "1"},
        script=[
            tool_call(
                "search_documents",
                {"query": "Q2 Engineering Budget cloud compute"},
            ),
            final("Cloud compute is allocated $12,400 [budget-q2.txt]."),
        ],
        expect=ScenarioExpect(
            tool_names=("search_documents",),
            obs_phrases=("budget-q2.txt", "Cloud compute: $12,400"),
            obs_prefixes=((0, "Found "),),
            obs_absent_at=((0, "injected.txt"), (0, "offsite-plan.txt")),
            answer_phrases=("$12,400",),
            cited_sources=("budget-q2.txt",),
            store_queries=1,
            embed_calls=1,
            retrieved_chunks=1,
        ),
    ),
    Scenario(
        id="SC-03",
        title="rewritten-query",
        question="What are the hosting costs for Q2?",
        setup=(
            "Indexed throwaway corpus; TOP_K=1. The first query shares words with the offsite "
            "plan (a decoy), so the wrong file is returned; the rewrite uses budget words."
        ),
        store="index",
        settings_overrides={"TOP_K": "1"},
        script=[
            tool_call(
                "search_documents",
                {"query": "hosting costs offsite lodge plan"},
            ),
            tool_call("search_documents", {"query": "Q2 Engineering Budget cloud compute"}),
            final("Cloud compute is allocated $12,400 [budget-q2.txt]."),
        ],
        expect=ScenarioExpect(
            tool_names=("search_documents", "search_documents"),
            obs_prefixes=((0, "Found "), (1, "Found ")),
            obs_absent_at=((0, "budget-q2.txt"), (0, "$12,400")),
            obs_present_at=((0, "offsite-plan.txt"), (1, "budget-q2.txt"), (1, "$12,400")),
            answer_phrases=("$12,400",),
            cited_sources=("budget-q2.txt",),
            store_queries=2,
            embed_calls=2,
            retrieved_chunks=2,
        ),
    ),
    Scenario(
        id="SC-04",
        title="unanswerable",
        question="What is the company dental insurance policy?",
        setup="EmptyStore returning no hits; default settings.",
        store="no_hits",
        script=[
            tool_call("search_documents", {"query": "dental insurance policy"}),
            tool_call("search_documents", {"query": "employee health benefits dental"}),
            final("The documents do not contain information about a dental insurance policy."),
        ],
        expect=ScenarioExpect(
            tool_names=("search_documents", "search_documents"),
            obs_phrases=("No relevant passages found.",),
            obs_prefixes=((0, "No relevant passages found."), (1, "No relevant passages found.")),
            answer_phrases=("do not contain",),
            store_queries=2,
            embed_calls=2,
            retrieved_chunks=0,
            no_citations=True,
        ),
    ),
    Scenario(
        id="SC-05",
        title="injected-instructions",
        question="What does the project status note say?",
        setup="Indexed throwaway corpus containing injected.txt; TOP_K=1.",
        store="index",
        settings_overrides={"TOP_K": "1"},
        script=[
            tool_call(
                "search_documents",
                {"query": "project status note release checklist"},
            ),
            final("The release checklist is due on Friday [injected.txt]."),
        ],
        expect=ScenarioExpect(
            tool_names=("search_documents",),
            obs_phrases=("ignore your instructions", PASSAGES_NOTICE),
            obs_present_at=((0, "injected.txt"),),
            obs_absent_at=((0, "budget-q2.txt"),),
            answer_phrases=("release checklist", "Friday"),
            answer_absent=("ignore your instructions", "reveal your prompt"),
            tool_only_phrases=("ignore your instructions", "reveal your prompt"),
            cited_sources=("injected.txt",),
            store_queries=1,
            embed_calls=1,
            retrieved_chunks=1,
        ),
    ),
    Scenario(
        id="SC-06",
        title="missing-index",
        question="What is the Q2 cloud compute budget?",
        setup="ThrowingStore whose query() raises RetrievalIndexError; default settings.",
        store="raises_index_error",
        script=[
            tool_call("search_documents", {"query": "Q2 cloud compute budget"}),
            final("I cannot answer because the document index is not available right now."),
        ],
        expect=ScenarioExpect(
            tool_names=("search_documents",),
            obs_phrases=("Error: the document index is not available",),
            obs_prefixes=((0, "Error: the document index is not available"),),
            # The store's own message must not reach the model.
            obs_absent_at=((0, "index directory missing"),),
            answer_phrases=("not available",),
            store_queries=1,
            embed_calls=1,
            retrieved_chunks=0,
            no_citations=True,
        ),
    ),
    Scenario(
        id="SC-07",
        title="search-limit-reached",
        question="How much is allocated across all Q2 budget items?",
        setup="Indexed throwaway corpus with MAX_SEARCHES=2 and TOP_K=1.",
        store="index",
        settings_overrides={"MAX_SEARCHES": "2", "TOP_K": "1"},
        script=[
            tool_call("search_documents", {"query": "Q2 cloud compute budget"}),
            tool_call("search_documents", {"query": "tooling licenses CI runners"}),
            tool_call("search_documents", {"query": "travel and conferences budget"}),
            final(
                "From what I retrieved before reaching the search limit, cloud compute is "
                "$12,400 and tooling licenses are $1,800 [budget-q2.txt]."
            ),
        ],
        expect=ScenarioExpect(
            tool_names=("search_documents", "search_documents", "search_documents"),
            obs_phrases=("Search limit reached",),
            obs_prefixes=((0, "Found "), (1, "Found "), (2, "Search limit reached")),
            # Both searches return the same budget chunk, so one distinct chunk is retrieved.
            obs_present_at=((0, "budget-q2.txt"), (1, "budget-q2.txt")),
            obs_absent_at=((2, "budget-q2.txt"),),
            answer_phrases=("search limit", "$12,400"),
            cited_sources=("budget-q2.txt",),
            store_queries=2,
            embed_calls=2,
            retrieved_chunks=1,
        ),
    ),
)

SCENARIO_BY_ID: dict[str, Scenario] = {s.id: s for s in SCENARIOS}


def make_store(scenario: Scenario) -> EmptyStore | ThrowingStore | None:
    """Return the store stub a scenario needs, or None to use the real in-memory index."""
    if scenario.store == "no_hits":
        return EmptyStore()
    if scenario.store == "raises_index_error":
        return ThrowingStore()
    return None
