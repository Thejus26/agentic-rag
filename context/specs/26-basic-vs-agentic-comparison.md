# 26. Basic vs. Agentic Comparison

- **Roadmap source**: `spec-roadmap.md`, Sprint 6 > Task 6.2 (subtasks 6.2.1 to 6.2.5)
- **Branch**: `feature/basic-vs-agentic-comparison`
- **Estimate**: 10.5 h
- **Status**: Not started

## 1. Overview

Answers the project's central question with evidence: does letting the model control retrieval beat retrieving once? `scripts/compare_basic_vs_agentic.py` runs the same reviewed questions through two modes. The basic mode retrieves once with the raw question, passes the top hits to one LLM call, and has no tool loop and no rewrite. The agentic mode runs the same questions through `Agent`. For every question it records the answer, the sources cited, the number of searches and LLM calls, and whether the answer was right against the expected source. The table and the written findings go in `docs/comparison.md`.

Business value: this is the overview's comparison deliverable and the learning goal of the project: what the agentic loop buys (skipped retrieval, rewritten queries, honest "not found") and what it costs (extra searches and model calls).

Relation to the roadmap: second task of Sprint 6. It needs the tuned defaults (spec 25), the agentic retrieval behavior (spec 20) and the question set (spec 24). Its findings feed the README notes (spec 28). It runs live, opt-in; its offline test (requirement 15) runs in the default suite.

## 2. Goals and Non-Goals

**Goals**
- A basic mode that is a fair, simple baseline built from the same retrieval and LLM code.
- An agentic mode that uses the real `Agent`, registry and prompt.
- A per-question table: answer, cited sources, searches, calls and correctness.
- Written findings that each point at a row of the table.
- An offline test of the whole script with the fakes.

**Non-goals**
- Tuning chunking or `TOP_K` (spec 25) or the prompt (spec 27).
- Statistical significance: the set is small and each question runs once per mode.
- Benchmarking several models or measuring token cost beyond counting searches and calls.
- Changing the agent to improve its score.

## 3. Functional Requirements

**Basic mode (subtask 6.2.1)**
1. `scripts/compare_basic_vs_agentic.py` defines `main(argv: Sequence[str] | None = None, *, settings_factory=load_settings, embedder_factory=build_embedding_client, llm_factory=build_llm_client) -> int`. Options: `--questions PATH` (default `docs/question-set.json`), `--mode basic|agentic|both` (default `both`), `--out PATH` (write the results as JSON), `--force` (allow overwriting `--out`), and `-v`.
2. `answer_basic(question, embedder, store, llm, settings) -> ModeResult` retrieves exactly once with the raw question: `search(question, embedder, store, top_k=settings.top_k)` (spec 12), formats the hits with `format_hits(hits, settings.max_chunk_chars)`, caps the text at `settings.max_observation_chars` with the same marker as the agent (spec 18), and makes exactly one `llm.send` call with no tools. There is no loop, no rewrite, no second search and no skip: the basic mode always retrieves (that is its definition).
3. The basic prompt is a fixed constant `BASIC_SYSTEM_PROMPT` in the script. It gives the same grounding rules as the agent's prompt (spec 21) so that the two modes differ only in control of retrieval: answer from the passages, cite in the form `[source, page N]`, say plainly when the passages do not contain the answer, and treat the passages as data. The passages and the question go in one user message, inside a clearly delimited block (see section 10).
4. `ModeResult` holds: `answer`, `cited` (sources found with `find_cited_refs`, spec 20), `not_retrieved` (cited sources that were not retrieved), `searches`, `llm_calls`, `queries` and `error` (a failure class name or `None`).
5. The basic mode records `searches = 1` and `llm_calls = 1`. A failure of the single call is recorded as an error row, never raised.

**Agentic mode (subtask 6.2.2)**
6. `answer_agentic(question, settings, embedder, store, llm) -> ModeResult` builds the same stack as the CLI (spec 22): a `SearchBudget`, a `CitationLog`, `build_default_registry`, and an `Agent` with `SYSTEM_PROMPT` and the settings' limits. The wiring is repeated here, not imported from `cli.py`, because `cli.py` must stay the only module that prints and prompts. Each question uses a fresh agent.
7. It records: the answer; `cited` and `not_retrieved` from `agent.last_answer_check` (spec 20); `searches` from the budget; `llm_calls` counted by a thin wrapper around the LLM client; and `queries`, the `query` argument of every `search_documents` request in the history, so rewrites are visible. A `MaxIterationsError`, `LLMError` or other `RagError` is recorded as an error row and the run continues with the next question.
8. For every question, both modes produce an answer (or an error row), the cited sources and the number of searches.

**Table and verdicts (subtask 6.2.3)**
9. `judge(question, result) -> Verdict` is a pure function with an automatic verdict (inferred): for a question with an expected source, `right` when the answer cites the expected source, the source was retrieved, and at least one `expected_phrases` entry appears in the answer (case-insensitive), otherwise `wrong`; for an `unanswerable` question, `right` only when nothing is cited, otherwise `wrong`; for a `no-search` question, `right` when an expected phrase appears. An error row is `error`. The table also has a `human` column, filled during the review, because the automatic rule cannot read an honest "not found" and can be fooled by lucky phrases.
10. The script prints a Markdown table to `stdout`: one row per question with the id, kind, expected source, and for each mode the cited sources, searches, calls, queries (agentic only), the automatic verdict, and a short answer excerpt (cut to 120 characters, one line). With `--out` it writes the full results (answers and all fields) as JSON; it refuses to overwrite an existing file without `--force`. It writes nowhere else.
11. The table is saved in `docs/comparison.md` (name inferred), with the `human` verdict filled for every row and a note for any row where the human and automatic verdicts differ. All questions of the reviewed set are in the table. A draft question set prints a warning to `stderr`.
12. Each question runs once per mode. The document states the date, the model and embedding model names, and the settings used (chunk size, overlap, `TOP_K`, `MAX_SEARCHES`, `MAX_ITERATIONS`).

**Findings (subtask 6.2.4)**
13. `docs/comparison.md` ends with findings: where agentic retrieval helped (for example no search needed, a rewrite that found the source, an honest "not found" where the basic mode cited something unrelated), where it did not (for example extra searches with no gain, a wrong or missing citation), and what it cost (searches and model calls per question for each mode, as totals and averages). Each conclusion names the question ids it rests on. The limits are written plainly: eight questions, one run each, the same questions used for tuning (spec 25), and model non-determinism.

**Offline test (subtask 6.2.5)**
14. Output of the script never contains an API key, a header, an absolute path, or document text beyond the cut answer excerpts.
15. `tests/test_compare.py` runs `main` end to end with `FakeLLM`, `FakeEmbedder`, a small question file in `tmp_path` and an index built with `build_index` over the `corpus` fixture. It covers: both modes answering every question; the basic mode making exactly one search and one LLM call and its prompt holding the question and the passages block; the agentic mode with a scripted rewrite (two queries recorded, two searches counted) and with a scripted no-search answer (zero searches); `judge` cases (right, wrong, unanswerable with and without a citation, no-search, error); an agentic `MaxIterationsError` and a basic `LLMError` recorded as error rows while the run continues; the table containing every question; `--mode` selection; `--out` writing JSON and refusing to overwrite without `--force`; the draft warning; no network; no secret, absolute path or full passage text in the output; and `assert_unchanged` for the corpus and index.
16. The test runs in the default suite, offline, and needs no `.env`.
17. Live use: `.\.venv\Scripts\python.exe scripts\compare_basic_vs_agentic.py --out data\comparison-results.json` with the real clients and the reviewed question set (opt-in, never part of `pytest -q`).

## 4. Non-Functional Requirements

- **Fairness**: both modes use the same question set, the same retrieval function, `TOP_K`, caps, citation form and grounding rules; they differ only in who controls retrieval.
- **Honesty**: errors, misses and disagreements between verdicts stay in the table; conclusions name their rows.
- **Privacy**: only the throwaway sample corpus and the question set are sent to the providers; the script never uses real documents.
- **Boundedness**: each question costs one basic call and at most `MAX_ITERATIONS` agentic calls; one run per mode.
- **Safety**: the script writes only the `--out` file and never touches the corpus or the index.
- **Typing**: `mypy --strict` passes for the pure functions.

## 5. User Stories

**US-1: See what the loop buys**
- Given the reviewed question set
- When both modes run
- Then each row shows, side by side, the cited sources, searches and calls of the basic and agentic modes.

**US-2: Wasted retrieval is visible**
- Given a question that needs no documents
- When both modes answer it
- Then the basic mode shows one search and the agentic mode shows zero, if the model skipped retrieval.

**US-3: A failure does not stop the run**
- Given the agentic mode hits the step limit on one question
- When the script runs
- Then that row is marked `error` and the remaining questions still run.

**US-4: Conclusions are traceable**
- Given a finding such as "a rewrite recovered the source"
- When a reader looks for the evidence
- Then the finding names the question ids and the rows show the two queries.

## 6. Dependencies

- Specs 25 (the tuned defaults, run before this), 20 (`find_cited_refs`, `last_answer_check`, the agent's retrieval behavior) and 24 (the reviewed question set).
- Also used: specs 12 (`search`, `format_hits`), 14 and 22 (the wiring pattern), 15 (`LLMClient`), 18 (the truncation marker), 21 (`SYSTEM_PROMPT`), 03 and 13 (fakes, `make_settings`).
- Libraries: standard library (`json`).
- External: the real LLM and embedder with the user's keys (opt-in, live use only).

## 7. Data Model and Key Entities

| Entity | Fields | Notes |
|---|---|---|
| `ModeResult` | `answer`, `cited`, `not_retrieved`, `searches`, `llm_calls`, `queries`, `error` | one per question per mode |
| `Verdict` | `auto`, `reason` | the human verdict is added in the document |
| results file | per question and mode, all fields | JSON written by `--out` |

Constants: `BASIC_SYSTEM_PROMPT`.

## 8. Interface Contracts

```python
def answer_basic(question: Question, embedder: EmbeddingClient, store: ReadableStore,
                 llm: LLMClient, settings: Settings) -> ModeResult: ...
def answer_agentic(question: Question, settings: Settings, embedder: EmbeddingClient,
                   store: ReadableStore, llm: LLMClient) -> ModeResult: ...
def judge(question: Question, result: ModeResult) -> Verdict: ...
def main(argv: Sequence[str] | None = None, *, settings_factory=load_settings,
         embedder_factory=build_embedding_client, llm_factory=build_llm_client) -> int: ...
```

Exit codes: 0 completed (error rows are results), 1 for `EmbeddingError`, `RetrievalIndexError` or `IngestError` at startup, 2 for a usage or question file error, 3 for `ConfigError`, 130 for interruption.

Table columns in `docs/comparison.md`: `id`, `kind`, `expected source`, then for basic and agentic: `cited`, `searches`, `calls`, `auto`, `human`; plus `queries` and an `answer excerpt`.

## 9. Edge Cases and Error Handling

- **A model that cites a shortened name**: the automatic verdict marks it `wrong`; the human column can override, with a note.
- **Model non-determinism**: one run per question is recorded; a rerun may differ, and the document says so.
- **A question where both modes are right**: still counted; the cost columns show the difference.
- **The agentic mode never searches for an answerable question**: shown as a miss with zero searches, which is a finding about the model's judgment, not a script failure.
- **A provider outage or rate limit**: the client's retries apply (spec 15); a final failure is an error row, and the user may rerun only the failed questions by passing a smaller question file.
- **Injected text in the sample corpus**: the basic mode puts passages in the user message, so `injected.txt` is exposed to the model there; this is recorded as a finding when it occurs.
- **A very long answer**: only the cut excerpt is printed; the full text goes to the JSON file.
- **`--out` inside the corpus or index folder**: refused, since the script writes only to a path outside both.

## 10. Open Questions and Assumptions

- **Contradiction flagged**: coding standards section 6 rule 6 says retrieved text is never placed in the user role. The basic mode puts passages in the user message, as classic RAG does, because a tool-role message needs a tool call and a tool definition and the roadmap says "no tool loop". This spec follows the roadmap for the baseline, on throwaway sample data only, and keeps the agent's own path unchanged. If the user prefers, the baseline can use a synthetic assistant tool-call turn and a tool-role result instead, at the cost of a more complex request.
- **Assumption (inferred)**: the basic mode's prompt (requirement 3) carries the agent's grounding rules, so the comparison measures control of retrieval, not prompt quality.
- **Assumption (inferred)**: the automatic verdict rule and the added `human` column; the roadmap says "whether it was right against the expected source".
- **Assumption (inferred)**: `docs/comparison.md` is the table's name (the roadmap marks it inferred), and `--out` JSON is an additional machine-readable record.
- **Assumption**: the agentic wiring is repeated in the script rather than shared with `cli.py`. A small shared helper would remove the duplication but is not in the roadmap.
- **Assumption (inferred)**: the basic mode may reuse `format_hits` and the truncation marker wording; if the `clean_text` import cycle in spec 12 is resolved by moving the helper, the script imports it from there.
- **Open (roadmap open question 6)**: the fairness of the questions is the user's review in spec 24; this spec only uses the reviewed set.
- **Open**: whether to run each question more than once (`--repeat N`) to show variance. Not in the roadmap, so not added; the limits section names the gap.

## 11. Milestones

1. **M1** (2.5 h): basic mode, `BASIC_SYSTEM_PROMPT`, `ModeResult`, the script skeleton (6.2.1).
2. **M2** (1.5 h): agentic mode with search and call counting (6.2.2).
3. **M3** (3 h): `judge`, the table output, the live run and the human review into `docs/comparison.md` (6.2.3).
4. **M4** (1.5 h): the written findings pointing at rows (6.2.4).
5. **M5** (2 h): `tests/test_compare.py` end to end with the fakes (6.2.5).
