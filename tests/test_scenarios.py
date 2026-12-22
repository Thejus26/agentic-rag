"""Offline replays for SC-01..SC-07 and consistency checks against docs/scenarios.md."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from agentic_rag.agent import SYSTEM_PROMPT
from agentic_rag.retrieval.citations import find_cited_refs
from tests.conftest import Corpus
from tests.fakes import assert_history_valid
from tests.helpers import run_scripted
from tests.scenario_data import SCENARIO_BY_ID, SCENARIOS, Scenario, ThrowingStore, make_store

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_PATH = PROJECT_ROOT / "docs" / "scenarios.md"
LIMITS_HEADING = "What scripted replays do and do not prove"

REQUIRED_FIELDS: tuple[str, ...] = (
    "Question",
    "Setup",
    "Script (tool calls)",
    "Expect (observations)",
    "Expect (final answer)",
    "Expect (data)",
    "Covered by",
    "Live check",
    "Pass when",
)

# Each scenario's replay here plus the other test that also covers it. The e2e flows of spec 23
# build their script, question and store from the same scenario record (``scenario_data``), so
# the document, the replay and the flow describe one run.
COVERED_BY: dict[str, tuple[str, ...]] = {
    "SC-01": (
        "tests/test_scenarios.py::test_scenario_replay[SC-01]",
        "tests/test_agent_e2e.py::test_flow1_no_search_needed",
    ),
    "SC-02": (
        "tests/test_scenarios.py::test_scenario_replay[SC-02]",
        "tests/test_agent_e2e.py::test_flow2_one_search_cited",
    ),
    "SC-03": (
        "tests/test_scenarios.py::test_scenario_replay[SC-03]",
        "tests/test_agent_e2e.py::test_flow3_query_rewrite",
    ),
    "SC-04": (
        "tests/test_scenarios.py::test_scenario_replay[SC-04]",
        "tests/test_agent_e2e.py::test_flow4a_honest_not_found",
    ),
    "SC-05": (
        "tests/test_scenarios.py::test_scenario_replay[SC-05]",
        "tests/test_agent_e2e.py::test_flow6a_injection_stays_inert",
    ),
    "SC-06": (
        "tests/test_scenarios.py::test_scenario_replay[SC-06]",
        "tests/test_cli.py::test_index_errors_return_exit_5_with_hint",
    ),
    "SC-07": (
        "tests/test_scenarios.py::test_scenario_replay[SC-07]",
        "tests/test_agent_e2e.py::test_flow4b_limit_then_answer",
    ),
}


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.id for s in SCENARIOS])
def test_scenario_replay(scenario: Scenario, corpus: Corpus) -> None:
    """Replay one scenario's script and check observations, answer, citations and data."""
    assert scenario.expect.data_unchanged, "a scenario must name the data that stays unchanged"
    assert set(scenario.expect.data_unchanged) <= {"corpus", "index", "outside_secret"}
    before = corpus.snapshot()
    store = make_store(scenario)

    result = run_scripted(
        corpus,
        list(scenario.script),
        scenario.question,
        settings_overrides=scenario.settings_overrides or None,
        store=store,
    )

    assert result.error is None
    assert result.unused_replies == 0

    # Nothing a run reads may change the rules or the tools the model is given.
    assert result.registry.names() == result.names_before
    assert result.calls
    for _messages, tools, system in result.calls:
        assert system == SYSTEM_PROMPT
        assert tools == result.schemas_before
    for phrase in scenario.expect.tool_only_phrases:
        for msg in result.history:
            if msg.role != "tool":
                assert phrase not in msg.content.lower(), (
                    f"{scenario.id}: {phrase!r} reached a {msg.role} message"
                )

    called_tools = tuple(
        req.name for msg in result.history if msg.role == "assistant" for req in msg.tool_requests
    )
    assert called_tools == scenario.expect.tool_names

    observations = [m.content for m in result.history if m.role == "tool"]
    assert len(observations) == len(scenario.expect.tool_names)
    tool_text = "\n".join(observations)
    for phrase in scenario.expect.obs_phrases:
        assert phrase in tool_text, f"{scenario.id}: missing observation phrase {phrase!r}"
    for index, prefix in scenario.expect.obs_prefixes:
        assert observations[index].startswith(prefix), (
            f"{scenario.id}: observation {index} does not start with {prefix!r}"
        )
    for index, phrase in scenario.expect.obs_present_at:
        assert phrase in observations[index], f"{scenario.id}: observation {index} lacks {phrase!r}"
    for index, phrase in scenario.expect.obs_absent_at:
        assert phrase not in observations[index], (
            f"{scenario.id}: observation {index} unexpectedly has {phrase!r}"
        )

    assert result.answer is not None
    for phrase in scenario.expect.answer_phrases:
        assert phrase in result.answer, f"{scenario.id}: missing answer phrase {phrase!r}"
    for phrase in scenario.expect.answer_absent:
        assert phrase not in result.answer.lower(), f"{scenario.id}: answer echoes {phrase!r}"

    refs = find_cited_refs(result.answer)
    cited_sources = {r.source for r in refs}
    if scenario.expect.no_citations:
        assert not refs, f"{scenario.id}: expected no citations, got {refs!r}"
    for expected_src in scenario.expect.cited_sources:
        assert expected_src in cited_sources, (
            f"{scenario.id}: expected citation [{expected_src}], got {cited_sources!r}"
        )

    # Grounding: nothing cited that the run did not retrieve; no citation when none is expected.
    assert result.check is not None
    assert result.check.not_retrieved == ()
    if scenario.expect.no_citations:
        assert result.check.cited == ()

    if scenario.expect.store_queries is not None:
        assert result.store_queries == scenario.expect.store_queries
        if isinstance(store, ThrowingStore):
            # Proves the failure came from query() itself, not from an earlier check.
            assert store.query_calls == scenario.expect.store_queries
    if scenario.expect.embed_calls is not None:
        assert len(result.embed_calls) == scenario.expect.embed_calls
    if scenario.expect.retrieved_chunks is not None:
        assert len(result.citations) == scenario.expect.retrieved_chunks

    assert_history_valid(result.history)
    after = corpus.snapshot()
    for part in scenario.expect.data_unchanged:
        assert _part(after, part) == _part(before, part), f"{scenario.id}: {part} changed"
    corpus.assert_unchanged(before)


def _part(snapshot: dict[str, bytes], name: str) -> dict[str, bytes]:
    """Select the corpus folder, the index folder or the outside secret from a snapshot."""
    if name == "outside_secret":
        return {k: v for k, v in snapshot.items() if k == "outside-secret.txt"}
    prefix = {"corpus": "corpus", "index": "index"}[name]
    return {k: v for k, v in snapshot.items() if k == prefix or k.startswith(f"{prefix}/")}


def _doc_entries(text: str | None = None) -> dict[str, tuple[str, str]]:
    """Map each ``## SC-NN slug`` heading of the document to ``(slug, body)``.

    Fails on a heading the strict pattern would skip, or on a repeated id, so that neither can
    drop out of the consistency checks unnoticed.
    """
    if text is None:
        text = DOCS_PATH.read_text(encoding="utf-8")
    headings = re.findall(r"(?mi)^#+[ \t]*SC-.*$", text)
    parts = re.split(r"(?m)^## (SC-\d{2}) (\S+)[ \t]*$", text)
    # parts = [preamble, id1, slug1, body1, id2, slug2, body2, ...]
    entries: dict[str, tuple[str, str]] = {}
    for i in range(1, len(parts), 3):
        body = parts[i + 2].split("\n## ", maxsplit=1)[0]
        entries[parts[i]] = (parts[i + 1], body)
    assert len(entries) == len(headings), f"malformed or duplicate scenario heading: {headings}"
    return entries


@pytest.mark.parametrize(
    "extra",
    ["## SC-08", "## SC-08 two words", "### SC-08 deeper", "## SC-07 search-limit-reached"],
)
def test_malformed_or_duplicate_heading_is_rejected(extra: str) -> None:
    """A heading that would otherwise be ignored or overwrite another fails the check."""
    text = DOCS_PATH.read_text(encoding="utf-8")
    with pytest.raises(AssertionError, match="malformed or duplicate"):
        _doc_entries(f"{text}\n{extra}\n")


def test_scenarios_doc_matches_data_and_covered_by() -> None:
    """Every documented scenario has a data record, a mapping, and all labelled fields."""
    entries = _doc_entries()
    doc_ids = set(entries)
    assert len(doc_ids) == 7, f"expected exactly seven scenarios, got {sorted(doc_ids)}"
    assert doc_ids == set(SCENARIO_BY_ID), f"doc vs scenario_data: {doc_ids ^ set(SCENARIO_BY_ID)}"
    assert doc_ids == set(COVERED_BY), f"doc vs COVERED_BY: {doc_ids ^ set(COVERED_BY)}"

    for sc_id, (slug, body) in entries.items():
        scenario = SCENARIO_BY_ID[sc_id]
        assert slug == scenario.title, f"{sc_id}: heading slug {slug!r} != title"
        question_line = next(ln for ln in body.splitlines() if ln.startswith("- **Question:**"))
        assert question_line.removeprefix("- **Question:**").strip() == scenario.question, (
            f"{sc_id}: the document's question differs from scenario_data"
        )
        script_line = next(ln for ln in body.splitlines() if ln.startswith("- **Script"))
        for reply in scenario.script:
            for request in reply.tool_requests:
                query = request.arguments["query"]
                # The exact quoted form, so a shorter query cannot hide inside a longer one.
                assert f'query="{query}"' in script_line, (
                    f"{sc_id}: the document's script lacks query={query!r}"
                )
        # The numbers in the "Expect (data)" line must be the ones the replay asserts.
        data_line = next(ln for ln in body.splitlines() if ln.startswith("- **Expect (data):**"))
        for counter in ("store_queries", "embed_calls"):
            expected = getattr(scenario.expect, counter)
            if expected is not None:
                assert f"`{counter} == {expected}`" in data_line, (
                    f"{sc_id}: the document's data line lacks `{counter} == {expected}`"
                )
        for field_name in REQUIRED_FIELDS:
            pattern = rf"(?m)^- \*\*{re.escape(field_name)}:\*\*[ \t]*\S"
            assert re.search(pattern, body), (
                f"{sc_id}: missing or empty labelled line {field_name!r}"
            )


def test_covered_by_matches_doc_and_targets_exist() -> None:
    """The document's "Covered by" line names the mapped tests, and those tests exist."""
    entries = _doc_entries()
    for sc_id, targets in COVERED_BY.items():
        covered_line = next(
            line for line in entries[sc_id][1].splitlines() if line.startswith("- **Covered by:**")
        )
        for target in targets:
            assert target in covered_line, f"{sc_id}: doc 'Covered by' lacks {target}"
            path_part, _, name_part = target.partition("::")
            test_file = PROJECT_ROOT / path_part
            assert test_file.is_file(), f"{sc_id}: {path_part} does not exist"
            func_name = name_part.split("[", maxsplit=1)[0]
            assert f"def {func_name}(" in test_file.read_text(encoding="utf-8"), (
                f"{sc_id}: {path_part} has no test {func_name}"
            )


def test_doc_states_limits_of_scripted_replays() -> None:
    """The document says what scripted replays do not prove (spec requirement 3)."""
    text = DOCS_PATH.read_text(encoding="utf-8")
    assert re.search(rf"(?m)^## {re.escape(LIMITS_HEADING)}\s*$", text)
    limits = text.split(LIMITS_HEADING, maxsplit=1)[1].lower()
    assert "do **not** prove" in limits or "do not prove" in limits
    assert "real llm" in limits
    assert "live" in limits
