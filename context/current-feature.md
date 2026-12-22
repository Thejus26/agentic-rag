# Current Feature: basic-vs-agentic-comparison

## Status

In Progress

## Goals

Spec: `context/specs/26-basic-vs-agentic-comparison.md` (roadmap 6.2). Branch: `feature/basic-vs-agentic-comparison`.

**Deliverables**
1. `scripts/compare_basic_vs_agentic.py`: `answer_basic`, `answer_agentic`, `judge`, table and JSON output, `main`.
2. `tests/test_compare.py`: offline end-to-end test with `FakeLLM`, `FakeEmbedder` and `tmp_path`.
3. `docs/comparison.md`: live-run table, human verdicts, findings naming question ids, limits, date, models and settings.

**Signatures**
```python
def answer_basic(question: Question, embedder: EmbeddingClient, store: ReadableStore,
                 llm: LLMClient, settings: Settings) -> ModeResult: ...
def answer_agentic(question: Question, settings: Settings, embedder: EmbeddingClient,
                   store: ReadableStore, llm: LLMClient) -> ModeResult: ...
def judge(question: Question, result: ModeResult) -> Verdict: ...
def main(argv: Sequence[str] | None = None, *, settings_factory=load_settings,
         embedder_factory=build_embedding_client, llm_factory=build_llm_client) -> int: ...
```
`ModeResult`: `answer, cited, not_retrieved, searches, llm_calls, queries, error`. `Verdict`: `auto` (`right|wrong|error`), `reason`. Constant: `BASIC_SYSTEM_PROMPT`.

**Options**: `--questions` (default `docs/question-set.json`), `--mode basic|agentic|both` (default `both`), `--out`, `--force`, `-v`.

**Behavior**
- Basic: one `search(question, ..., top_k=settings.top_k)`, `format_hits(hits, settings.max_chunk_chars)`, cap at `max_observation_chars` with the agent's marker, one `llm.send` with no tools. `searches=1`, `llm_calls=1`. Passages and question in one delimited user message.
- Agentic: fresh `SearchBudget`, `CitationLog`, `build_default_registry`, `Agent(SYSTEM_PROMPT, settings limits)` per question. Wiring repeated, not imported from `cli.py`.
- `judge`: expected source: `right` if cited, retrieved and one `expected_phrases` entry is in the answer (case-insensitive). `unanswerable`: `right` only if nothing cited. `no-search`: `right` if an expected phrase appears. Error row: `error`.
- Table on stdout (answer excerpt: 120 chars, one line). `--out` writes full JSON, refuses overwrite without `--force`, refuses paths inside corpus or index. Draft question set warns on stderr.

**Errors**
- Per question: `RagError` (incl. `MaxIterationsError`, `LLMError`) becomes an error row (class name); the run continues.
- Startup: `EmbeddingError`, `RetrievalIndexError`, `IngestError` exit 1; usage or question-file error exit 2; `ConfigError` exit 3; interrupt 130; completed run 0, even with error rows.

**Tool schema**: no new tool; `search_documents` is unchanged.

**Test scenarios**
- Both modes answer every question; table lists every id; `--mode` selection.
- Basic: exactly one search and one LLM call, no tools; prompt holds the question and passages block.
- Agentic: scripted rewrite (2 queries, 2 searches); scripted no-search answer (0 searches).
- `judge`: right, wrong, unanswerable with and without citation, no-search, error.
- Agentic `MaxIterationsError` and basic `LLMError` become error rows; run continues.
- `--out` writes JSON and refuses overwrite without `--force`; draft warning.
- No network, no secret, absolute path or full passage text in output; `assert_unchanged` on corpus and index.

## Notes

**Reuse**
- `src/agentic_rag/evaluation.py` holds `Question` (with `expected_phrases`), `load_questions`, `configure_logging` and `make_streams_safe`, shared by both evaluation scripts.
- Also: `search`, `format_hits`, `find_cited_refs` (returns `CitedRef(source, page)`), `Agent.last_answer_check`, `quiet_http_client_loggers`; tests use `make_settings`, `build_index`, `corpus`.
- The truncation helper is private: `agentic_rag.agent._truncate`.

**Pitfalls found in the code**
- On `LLMError` the agent rolls its history back, and `last_answer_check` is not set. For error rows, `queries` from history will be empty; the LLM wrapper that counts calls could record requested queries too.
- `ToolRequest.arguments` can be a raw string (invalid JSON); skip those when collecting `queries`.
- `searches` comes from `SearchBudget.used`, which counts searches consumed, not requests refused at the limit.

**Boundaries**
- No changes to the prompt, chunking or `TOP_K`. No new dependencies.
- Added after the first live run, at the user's request: `top_k` is clamped instead of rejected by schema (specs 13, 14 updated), and `find_cited_refs` reads `\u3010source\u3011` citations. Commit separately from the comparison.
- The script writes only the `--out` file; `print` is allowed in `scripts/`.
- Tests are offline and need no `.env`. The live run is opt-in: `.\.venv\Scripts\python.exe scripts\compare_basic_vs_agentic.py --out data\comparison-results.json`.
- No graphify graph exists (`graphify-out/graph.json` is absent).

**Open points for the user**
- Spec section 10: the basic mode puts passages in the user role, against coding standards section 6 rule 6. The spec follows the roadmap; the alternative is a synthetic tool-call turn plus tool result.
- The `human` verdict column is filled during the user's review of the live run, which needs real keys in `.env`.

## History

<!-- Newest first. Add an entry here when a feature is completed; older entries move to feature-history.md -->
- **tune-retrieval-defaults** (2026-12-22): Added `scripts/eval_retrieval.py` (retrieval-only evaluation script with pure `evaluate_retrieval` and CLI `main`) and `tests/test_eval_retrieval.py` (7 offline tests plus logging-state restore fixture); enlarged `data/corpus/` with 4 multi-paragraph sample docs; ran baseline `1000/200/5` (20 chunks), `500/100/5` (36 chunks), and `1000/200/3` (20 chunks) with `BAAI/bge-small-en-v1.5` (all tied at 4/4, rank 1.00; score gap 0.02–0.03), recorded `Measured results` in `docs/retrieval-decisions.md`, kept baseline `1000/200/5` with no relevance threshold, rebuilt `data/index`, and confirmed 4/4.
- **scenario-set-and-question-set** (2026-12-22): Added `docs/scenarios.md` (SC-01 to SC-07 with 9 labelled fields each), `docs/question-set.json` (8 reviewed questions, 2 per kind), `tests/scenario_data.py` (shared scripted flows and `ThrowingStore`), `tests/test_scenarios.py` (offline replays, `COVERED_BY`, consistency test), and `tests/test_question_set.py` (validates question set against `corpus` fixture); updated `tests/test_agent_e2e.py` to reuse shared scripts.
- **offline-end-to-end-tests** (2026-12-22): Added `RunResult` and `run_scripted(...)` in `tests/helpers.py` and created `tests/test_agent_e2e.py` with 11 offline end-to-end tests covering all 6 spec 23 flows (no search, one search cited, rewrite, honest not found / limit / never stops, oversized chunk truncation, injection inert / obeying model) plus `test_default_limits_are_used` (11 passed in 2.35s, ruff/format/mypy clean).
- **cli** (2026-12-22): Added `src/agentic_rag/cli.py` (single-question and interactive modes, `-v`/`-vv` logging, `quiet_http_client_loggers()`, safe streams with `errors="replace"`, exit codes 0/1/2/3/4/5/6/130, fixed error wording with ingest hint), `src/agentic_rag/__main__.py`, updated `context/code-build.md` section 3 with exit codes 5 and 6, and created `tests/test_cli.py` with 25 offline tests (25 passed, ruff/format/mypy clean).
- **system-prompt** (2026-12-22): Added `SYSTEM_PROMPT: str` constant in `src/agentic_rag/agent.py` covering spec 21 requirements (role, `search_documents`-only tool limit, agent-decided retrieval, in-loop relevance check, query rewriting, search limit handling, no-results/ungrounded honesty, `[source, page N]` / `[source]` citations, untrusted data, tool errors, truncation note, clarifying questions) and created `tests/test_agent_prompt.py` with 18 offline tests (18 passed, ruff/format/mypy clean).
