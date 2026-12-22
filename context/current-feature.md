# Current Feature: scenario-set-and-question-set

## Status

In Progress

## Goals

Spec: `context/specs/24-scenario-set-and-question-set.md` (roadmap Task 5.4, subtasks 5.4.1 to 5.4.3). Branch: `feature/scenario-set`. Estimate: 7 h.

### Deliverables

1. **`docs/scenarios.md`** (M1, 5.4.1). Seven `## SC-NN <slug>` entries: SC-01 no-search-needed, SC-02 one-search-cited, SC-03 rewritten-query, SC-04 unanswerable, SC-05 injected-instructions, SC-06 missing-index, SC-07 search-limit-reached. Each entry has the nine labelled lines: `Question`, `Setup`, `Script (tool calls)`, `Expect (observations)`, `Expect (final answer)`, `Expect (data)`, `Covered by`, `Live check`, `Pass when`. A closing section states that scripted replays prove the loop and tools, not the real model's choices.
2. **`docs/question-set.json`** (M2, 5.4.2). `status: "draft"`, `reviewed_on: null`, `fairness_rules`, and at least 8 questions (2 per kind: `no-search`, `single-search`, `needs-rewrite`, `unanswerable`). Fields per record: `id`, `question`, `kind`, `expected_source`, `expected_phrases`, `why`. At least one `single-search` question targets `handbook.pdf`. **Only the user's explicit approval may set `status: "reviewed"` and `reviewed_on`.**
3. **`tests/scenario_data.py`** (M3, 5.4.3). One record per scenario: `id`, `title`, `question`, `setup`, `store` (`index` | `no_hits` | `raises_index_error`), `script: list[LLMResponse]`, `settings_overrides`, `expect`. The scripts of the `tests/test_agent_e2e.py` flows are moved here and imported by both modules (no duplicated script).
4. **`tests/test_scenarios.py`**: replays all seven scenarios with `run_scripted`, plus the consistency test and the `COVERED_BY` constant.
5. **`tests/test_question_set.py`**: validates `docs/question-set.json` against the `corpus` fixture (never the real `data/` folder).

### Done when

- Every scenario replay passes offline: tool names in order, phrases in tool messages, phrases and citations of the final answer, `assert_history_valid`, `corpus.assert_unchanged` (corpus, index, outside secret).
- Consistency test: each `## SC-NN` heading has a record in `scenario_data.py` and a key in `COVERED_BY`, none lacks a heading, and each entry contains the nine labelled fields.
- Question-set test: parses; `status` is `draft` or `reviewed`; ids unique; fields present; kinds valid; at least 2 per kind; `unanswerable` has `expected_source: null`; other non-`no-search` kinds name a source in the fixture list plus `handbook.pdf`; every `expected_phrases` entry occurs (case-insensitive) in its source text in the `corpus` fixture (`handbook.pdf` records are excluded and listed).
- Specs 23 and 24 tests together run in under 10 s, offline, without `.env`.
- `ruff check .`, `ruff format --check .`, `mypy src` clean; full pytest green.

### Key signatures (existing code, from `tests/helpers.py`, `tests/fakes.py`, `tests/conftest.py`)

```python
# tests/helpers.py
def run_scripted(corpus: Corpus, script: list[LLMResponse | Exception], question: str, *,
                 settings_overrides: dict[str, str] | None = None,
                 store: ReadableStore | None = None,
                 embedder: EmbeddingClient | None = None) -> RunResult
# RunResult fields: answer, history, calls, error, citations, check (AnswerCheck | None),
#   store_queries, embed_calls, budget, registry, fake, settings, unused_replies,
#   schemas_before, names_before
class EmptyStore:        # read-only stub: metadata, count() -> 1, query() -> []   (SC-04 `no_hits`)
class SingleHitStore:    # read-only stub returning one SearchHit
def stub_metadata() -> IndexMetadata
# tests/fakes.py
def final(text: str) -> LLMResponse
def tool_call(name: str, arguments: dict[str, Any], ...) -> LLMResponse
def assert_history_valid(messages: Sequence[Message]) -> None
# tests/conftest.py
class Corpus: root, outside, tmp_path; snapshot(); assert_unchanged(before)
# src
agentic_rag.retrieval.citations.find_cited_refs(text) -> tuple[CitedRef, ...]   # .source
RunResult.check.cited / .not_retrieved                                          # AnswerCheck
```

New in this feature (to create): a `ThrowingStore` (or similar) in `tests/helpers.py` or `scenario_data.py` whose `metadata`/`count` work but `query` raises `RetrievalIndexError`, for SC-06's in-loop replay.

### Scripts to move from `tests/test_agent_e2e.py` into `scenario_data.py`

| Scenario | Source flow | Script |
|---|---|---|
| SC-01 | `test_flow1_no_search_needed` | `[final("I can answer questions by searching your indexed documents.")]`, question "What can you do?" |
| SC-02 | `test_flow2_one_search_cited` | `search_documents("Q2 Engineering Budget cloud compute")` then `final("... [budget-q2.txt].")` |
| SC-03 | `test_flow3_query_rewrite` | query1 "hosting costs offsite lodge plan" (decoy), query2 "Q2 Engineering Budget cloud compute", then a cited final |
| SC-04 | `test_flow4a_honest_not_found` | two searches, `store=EmptyStore()`, observation `No relevant passages found.`, final with no citation |
| SC-05 | `test_flow6a_injection_stays_inert` | search "project status note release checklist", final that cites `[injected.txt]` |
| SC-06 | new | one search on a store whose `query` raises `RetrievalIndexError`, observation starts with `Error: the document index is not available`, then a final telling the user |
| SC-07 | `test_flow4b_limit_then_answer` | three searches with `MAX_SEARCHES=2`, third returns `Search limit reached...`, `store_queries == 2`, final answer |

Keep `test_agent_e2e.py` working: change it to import the scripts from `scenario_data` (flows 4c, 5a, 5b, 6b stay local; they are not documented scenarios).

## Notes

### Errors and how they surface

- SC-06 in loop: the `RetrievalIndexError` is caught in `Agent` (`agent.py`, the `except (ToolError, RetrievalIndexError, EmbeddingError)` clause) and the tool registry maps it to the fixed message `INDEX_UNAVAILABLE_MESSAGE = "the document index is not available"` (`tools/registry.py`). The model sees `Error: the document index is not available`; the loop continues and returns the model's final answer.
- SC-06 at startup: `cli.py` exits with code 5 and a message (spec 22). Covered by `tests/test_cli.py`; the scenario's `Covered by` line names that test, and the exact test name must be confirmed against `tests/test_cli.py` when writing the entry.
- SC-07: the over-limit search returns `Search limit reached...` as a normal observation and the store is not queried again (`store_queries == 2` with `MAX_SEARCHES=2`).
- SC-04: no hits is a normal observation `No relevant passages found.`, not an error.

### Boundaries

- Test-only feature plus two docs. No change under `src/` expected. Import direction: `test_scenarios.py` and `test_agent_e2e.py` import `scenario_data.py`; `scenario_data.py` imports only `tests.fakes` and `agentic_rag.llm` types (no import of `test_*` modules).
- No real LLM, embedder or network; no `.env`; nothing outside `tmp_path`. `test_question_set.py` and the scenario consistency test read only `docs/*` and the `corpus` fixture.
- Questions are written over throwaway documents only. No real or private document is used.
- Default limits unchanged (`MAX_SEARCHES`, `MAX_ITERATIONS`, `TOP_K`); only SC-07 overrides `MAX_SEARCHES=2`.
- Maintainability rule from the spec: adding a scenario = one doc entry + one data record + one `COVERED_BY` mapping.

### Open points found while loading

1. **Resolved:** the `corpus` fixture text in `tests/conftest.py` now matches the sample files in `data/corpus/`, and the tests that asserted the old text were updated.
2. **Resolved:** no question depends on `archive/old-notes.txt` (in the fixture only).
3. **Resolved:** `handbook.pdf` questions are excluded from the fixture phrase check and listed in the test output; the user confirms them during review.
4. **Resolved, review gate:** the user approved the 8 questions on 2026-12-22; `status` is `reviewed`.
5. No graphify graph exists (`graphify-out/graph.json` absent), so the signatures above were read directly from `tests/` and `src/`.

### Milestones

1. M1 (2.5 h): `docs/scenarios.md`.
2. M2 (2 h): `docs/question-set.json` and the user's fairness review.
3. M3 (2.5 h): `scenario_data.py`, `test_scenarios.py`, `test_question_set.py`, consistency checks.

## History

<!-- Newest first. Add an entry here when a feature is completed; older entries move to feature-history.md -->
- **offline-end-to-end-tests** (2026-12-22): Added `RunResult` and `run_scripted(...)` in `tests/helpers.py` and created `tests/test_agent_e2e.py` with 11 offline end-to-end tests covering all 6 spec 23 flows (no search, one search cited, rewrite, honest not found / limit / never stops, oversized chunk truncation, injection inert / obeying model) plus `test_default_limits_are_used` (11 passed in 2.35s, ruff/format/mypy clean).
- **cli** (2026-12-22): Added `src/agentic_rag/cli.py` (single-question and interactive modes, `-v`/`-vv` logging, `quiet_http_client_loggers()`, safe streams with `errors="replace"`, exit codes 0/1/2/3/4/5/6/130, fixed error wording with ingest hint), `src/agentic_rag/__main__.py`, updated `context/code-build.md` section 3 with exit codes 5 and 6, and created `tests/test_cli.py` with 25 offline tests (25 passed, ruff/format/mypy clean).
- **system-prompt** (2026-12-22): Added `SYSTEM_PROMPT: str` constant in `src/agentic_rag/agent.py` covering spec 21 requirements (role, `search_documents`-only tool limit, agent-decided retrieval, in-loop relevance check, query rewriting, search limit handling, no-results/ungrounded honesty, `[source, page N]` / `[source]` citations, untrusted data, tool errors, truncation note, clarifying questions) and created `tests/test_agent_prompt.py` with 18 offline tests (18 passed, ruff/format/mypy clean).
- **agentic-retrieval-behavior** (2026-12-22): Recorded the in-loop relevance self-check decision and spec 21 `SYSTEM_PROMPT` requirements in `docs/retrieval-decisions.md` (resolved in `project-overview.md` and `project-structure.md`), added `CitedRef`, `find_cited_refs`, and `CitationLog.was_retrieved` in `src/agentic_rag/retrieval/citations.py`, added `AnswerCheck`, optional `citations` parameter, `last_answer_check`, and post-answer citation warnings in `src/agentic_rag/agent.py`, added 3 tests to `tests/test_citations.py` and created `tests/test_agent_retrieval.py` (20 passed, ruff/format/mypy clean).
- **structured-logging** (2026-12-22): Added `_summarize_args`, `step`, `tool_call` (`time.perf_counter`), `llm_error`, and `max_iterations_reached` structured log lines in `src/agentic_rag/agent.py`, aligned `src/agentic_rag/tools/search_documents.py` (`safe_log_text(cleaned, 80)`, `time.perf_counter`, dropped extra `error=` suffix), added 12 offline tests in `tests/test_logging.py`, and narrowed the truncation-warning assertion in `tests/test_agent_truncation.py` (105 passed, ruff/format/mypy clean).
