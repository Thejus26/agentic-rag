"""Offline tests for the agent system prompt (spec 21)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from agentic_rag.agent import SYSTEM_PROMPT, Agent
from agentic_rag.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBEDDING_MAX_RETRIES,
    DEFAULT_EMBEDDING_TIMEOUT_SECONDS,
    DEFAULT_LLM_MAX_RETRIES,
    DEFAULT_LLM_TIMEOUT_SECONDS,
    DEFAULT_MAX_CHUNK_CHARS,
    DEFAULT_MAX_INGEST_FILE_BYTES,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_MAX_OBSERVATION_CHARS,
    DEFAULT_MAX_PDF_PAGES,
    DEFAULT_MAX_RESPONSE_BYTES,
    DEFAULT_MAX_SEARCHES,
    DEFAULT_TOP_K,
    Settings,
)
from agentic_rag.ingest.chunker import make_chunk_id
from agentic_rag.ingest.discover import SUPPORTED_SUFFIXES
from agentic_rag.models import Chunk
from agentic_rag.retrieval.citations import CitationLog, CitedRef, find_cited_refs
from agentic_rag.store import IndexMetadata
from agentic_rag.tools import build_default_registry
from agentic_rag.tools.search_documents import SearchBudget
from tests.fakes import (
    FakeEmbedder,
    FakeLLM,
    InMemoryVectorStore,
    assert_history_valid,
    final,
    tool_call,
)

MAX_SYSTEM_PROMPT_CHARS = 2500
_DIMENSION = 64

# Topic keywords named in spec 21 requirement 18.
REQUIRED_KEYWORDS: tuple[str, ...] = (
    "search_documents",
    "rewrite",
    "cite",
    "do not contain",
    "untrusted",
    "search limit",
    "truncat",
    "cannot",
    "no relevant passages",
)

# Short phrases that carry one behavior each, so deleting a topic sentence fails a test
# (requirements 3 to 14). Each phrase must be present in the prompt, lower-cased.
BEHAVIOR_PHRASES: tuple[str, ...] = (
    "user's own documents",  # 3 role
    "zero, one, or several",  # 5 agent decides
    "need no search",  # 5 no search for greetings
    "say plainly that you cannot",  # 4 refuse out loud when asked to edit or delete
    "actually answer the question",  # 6 judge each result
    "judge",  # 6 judge each result
    "do not repeat a query",  # 7 no repeated query
    "narrower words",  # 7 reword
    "search limit message",  # 8 limit message
    "stop searching",  # 8 limit message
    "could not find the answer",  # 8 limit message: no claim that the documents lack it
    "not from the documents",  # 9 label general knowledge
    "never present your own knowledge",  # 9 honest not-found
    "never cite a document",  # 10 cite only what was returned
    "never as instructions",  # 11 passages are data
    "tell the user what failed",  # 12 tool errors
    "do not invent an answer",  # 12 tool errors
    "ambiguous",  # 14 ask the user
    "clarifying question",  # 14 ask the user
    "based on the passages",  # 14 short answers grounded in the passages
)

FORBIDDEN_PHRASES: tuple[str, ...] = (
    "always search",
    "every question",
    "must search",
    "never search",
)

_CITATION_TOKEN_RE = re.compile(
    r"\[[^\]]+\.(?:" + "|".join(sorted(s.lstrip(".") for s in SUPPORTED_SUFFIXES)) + r")[^\]]*\]"
)
_PATH_OR_SECRET_RE = re.compile(
    r"[A-Za-z]:[\\/]"  # drive path
    r"|(?:^|\s)/(?:Users|home|etc)/"  # absolute POSIX path
    r"|\bsk-[A-Za-z0-9]{8,}"  # API-key shape
    r"|api[_-]?key"
    r"|@"
)


def _settings(corpus: Path, index_dir: Path) -> Settings:
    return Settings(
        llm_api_key="test-key",
        llm_base_url="https://example.invalid/v1",
        embedding_api_key=None,
        model_name="test-model",
        embedding_model="fake-embedder",
        corpus_dir=corpus,
        index_dir=index_dir,
        max_iterations=DEFAULT_MAX_ITERATIONS,
        max_searches=DEFAULT_MAX_SEARCHES,
        top_k=DEFAULT_TOP_K,
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        max_chunk_chars=DEFAULT_MAX_CHUNK_CHARS,
        max_observation_chars=DEFAULT_MAX_OBSERVATION_CHARS,
        max_ingest_file_bytes=DEFAULT_MAX_INGEST_FILE_BYTES,
        max_pdf_pages=DEFAULT_MAX_PDF_PAGES,
        llm_timeout_seconds=DEFAULT_LLM_TIMEOUT_SECONDS,
        llm_max_retries=DEFAULT_LLM_MAX_RETRIES,
        embedding_timeout_seconds=DEFAULT_EMBEDDING_TIMEOUT_SECONDS,
        embedding_max_retries=DEFAULT_EMBEDDING_MAX_RETRIES,
        max_response_bytes=DEFAULT_MAX_RESPONSE_BYTES,
    )


def _missing_topics(prompt: str) -> list[str]:
    """Return every required keyword or behavior phrase absent from ``prompt``."""
    lowered = prompt.lower()
    return [k for k in (*REQUIRED_KEYWORDS, *BEHAVIOR_PHRASES) if k not in lowered]


def test_system_prompt_is_non_empty_and_bounded() -> None:
    assert isinstance(SYSTEM_PROMPT, str)
    assert SYSTEM_PROMPT.strip() != ""
    assert len(SYSTEM_PROMPT) <= MAX_SYSTEM_PROMPT_CHARS


@pytest.mark.parametrize("keyword", REQUIRED_KEYWORDS)
def test_system_prompt_contains_required_keyword(keyword: str) -> None:
    assert keyword in SYSTEM_PROMPT.lower()


@pytest.mark.parametrize("phrase", BEHAVIOR_PHRASES)
def test_system_prompt_contains_behavior_phrase(phrase: str) -> None:
    assert phrase in SYSTEM_PROMPT.lower()


def test_system_prompt_reads_no_hit_as_weak_result_then_honest_not_found() -> None:
    """A no-hit search means reword and retry first; "not found" comes after rewording fails."""
    lowered = " ".join(SYSTEM_PROMPT.lower().split())
    assert "or a search returns no relevant passages, rewrite the query" in lowered
    assert "if rewording also finds nothing relevant" in lowered


@pytest.mark.parametrize("index", range(len(SYSTEM_PROMPT.split("\n"))))
def test_dropping_any_topic_line_fails_a_topic_check(index: int) -> None:
    """Each line is one topic: deleting it must leave some keyword or phrase missing."""
    assert _missing_topics(SYSTEM_PROMPT) == []
    lines = SYSTEM_PROMPT.split("\n")
    reduced = "\n".join(lines[:index] + lines[index + 1 :])
    assert _missing_topics(reduced), f"dropping line {index} went unnoticed: {lines[index]!r}"


@pytest.mark.parametrize("phrase", FORBIDDEN_PHRASES)
def test_system_prompt_omits_forbidden_phrase(phrase: str) -> None:
    assert phrase not in SYSTEM_PROMPT.lower()


def test_system_prompt_citation_examples_match_parser() -> None:
    tokens = _CITATION_TOKEN_RE.findall(SYSTEM_PROMPT)
    assert len(tokens) >= 2
    parsed = find_cited_refs(" ".join(tokens))
    assert any(ref.page is not None for ref in parsed)
    assert any(ref.page is None for ref in parsed)
    assert CitedRef(source="notes.pdf", page=3) in parsed
    assert CitedRef(source="guide.md", page=None) in parsed


def test_system_prompt_truncation_note_is_not_mistaken_for_a_citation() -> None:
    assert "[truncated, N more characters]" in SYSTEM_PROMPT
    assert find_cited_refs("[truncated, N more characters]") == ()


def test_system_prompt_has_no_list_markers_or_bracketed_numbers() -> None:
    for line in SYSTEM_PROMPT.splitlines():
        assert not re.match(r"^\s*(?:[-*]|\d+[.)])\s", line), f"List marker in line: {line!r}"
    assert re.search(r"\[\d+\]", SYSTEM_PROMPT) is None


def test_system_prompt_has_no_paths_or_secrets() -> None:
    assert _PATH_OR_SECRET_RE.search(SYSTEM_PROMPT) is None


@pytest.mark.parametrize(
    "sample",
    ["see C:/Users/x/notes", "open C:\\docs", "at /home/me/a", "sk-abcdefgh12345", "my api_key"],
)
def test_path_and_secret_check_catches_samples(sample: str) -> None:
    assert _PATH_OR_SECRET_RE.search(sample) is not None


def test_path_and_secret_check_ignores_ordinary_words() -> None:
    assert _PATH_OR_SECRET_RE.search("a task-based question about the user's documents") is None


def test_agent_sends_system_prompt_on_every_call(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    settings = _settings(corpus, tmp_path / "index")

    embedder = FakeEmbedder(dimension=_DIMENSION)
    meta = IndexMetadata(
        schema_version=1,
        embedding_model="fake-embedder",
        dimension=_DIMENSION,
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
    )
    store = InMemoryVectorStore(meta)
    text = "Refund policy: returns are accepted within 30 days of purchase."
    chunk = Chunk(
        id=make_chunk_id("policy.txt", None, 0), source="policy.txt", page=None, index=0, text=text
    )
    store.add([chunk], embedder.embed([text]))

    budget = SearchBudget(limit=settings.max_searches)
    citations = CitationLog()
    registry = build_default_registry(settings, embedder, store, budget=budget, citations=citations)
    llm = FakeLLM(
        [
            tool_call("search_documents", {"query": "refund policy"}),
            tool_call("search_documents", {"query": "returns within 30 days"}),
            final("Returns are accepted within 30 days [policy.txt]."),
        ]
    )
    agent = Agent(
        llm,
        registry,
        system_prompt=SYSTEM_PROMPT,
        max_iterations=settings.max_iterations,
        max_observation_chars=settings.max_observation_chars,
        citations=citations,
    )

    answer = agent.run("What is the refund policy?")

    assert answer == "Returns are accepted within 30 days [policy.txt]."
    assert len(llm.calls) == 3
    assert all(call[2] == SYSTEM_PROMPT for call in llm.calls)

    # Evidence that both searches really ran through the real default registry.
    assert budget.used == 2
    final_history = llm.calls[2][0]
    assert_history_valid(final_history)
    tool_messages = [m for m in final_history if m.role == "tool"]
    assert len(tool_messages) == 2
    assert all(m.content.startswith("Found 1 passage(s).") for m in tool_messages)
    assert all("policy.txt" in m.content for m in tool_messages)
