# Current Feature: live-runs

Spec: `context/specs/27-live-runs-and-transcripts.md` (Sprint 6, Task 6.3). Branch: `feature/live-runs`.

## Status

In Progress

## Goals

### Deliverables
1. `tests/test_live_llm.py`: one `@pytest.mark.live` smoke test. Two-note corpus in `tmp_path`, `ingest_corpus` with the real embedder, then `cli.main([question], settings_factory=...)` with real clients; assert exit 0 and a non-empty answer only. Skip with a reason when `LLM_API_KEY` is unset. Never print or log a key. The `live` marker and `-m 'not live'` are already in `pyproject.toml`.
2. `scripts/run_live.py <scenario-id> "<question>" --out PATH [--force]`: one scenario, real clients, same wiring as `cli._start`; writes the transcript.
3. `docs/transcripts/SC-01..SC-07-<slug>.md`: seven transcripts, each with a `Result: pass | fail | not demonstrated. <one sentence>` note.
4. `docs/transcripts/README.md`: findings table (`id`, `scenario`, `observation`, `action`: fixed or follow-up).
5. `scripts/scan_transcripts.py` and `tests/test_scan_transcripts.py`.

### Transcript content
- Header: scenario id, date, LLM and embedding model names (never a key), `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `MAX_SEARCHES`, `MAX_ITERATIONS`, exit result, before/after hashes of every file in `data/corpus/` and the index folder (must match), review note.
- Body: captured `INFO` and `WARNING` log lines, message history (roles, tool requests, stored observations), final answer, `last_answer_check`, number of searches.

### Scan patterns (output is `file:line pattern-name` only; exit 0 clean, 1 on a hit; read-only)
Values of `LLM_API_KEY` and `EMBEDDING_API_KEY` from settings; `Bearer `; `sk-`; home folder path and user name; absolute corpus or index path; email addresses. Targets: `docs/transcripts/` plus any log file given.

### Key signatures
- `load_settings(env: Mapping[str, str] | None = None) -> Settings` (with a mapping, `.env` is not read, so the smoke test must merge `dotenv_values` with `os.environ` itself before overriding `CORPUS_DIR`/`INDEX_DIR`)
- `ingest_corpus(settings, embedder) -> IngestReport`
- `build_embedding_client(settings, *, cache_dir=None)`, `build_llm_client(settings)`
- `IndexMetadata(embedding_model, dimension, chunk_size, chunk_overlap)`, `open_store(index_dir, expected) -> ReadableStore`
- `SearchBudget(limit)` (`.used`), `CitationLog()`, `build_default_registry(settings, embedder, store, *, budget, citations)`
- `Agent(llm, registry, *, system_prompt, max_iterations, max_observation_chars, citations)`; `.run()`, `.history`, `.last_answer_check -> AnswerCheck(cited, not_retrieved, retrieved_sources)`
- `cli.main(argv, *, input_fn, settings_factory, embedder_factory, llm_factory) -> int`; `cli.quiet_http_client_loggers` is in `llm.py`
- Reusable pattern: `_validate_out_path` / `_is_inside` in `scripts/compare_basic_vs_agentic.py`

### Errors
- `ConfigError`, `RetrievalIndexError`, `EmbeddingError`: the script exits with the CLI's codes (3, 5, 6) and a fixed message.
- `MaxIterationsError` (exit 4) and `LLMError` (exit 1): still write the transcript with the exit code. `agent.history` is rolled back on `LLMError`, so that transcript may hold only the logs. Do not retry in a loop.

### Test scenarios
- Scanner: each pattern is found in a temp file; a clean file passes; the fake key never appears in output; files are not modified.
- `run_live.py` (not asked for by the spec; small offline tests with the fake LLM): refuses a `CORPUS_DIR` other than the project's `data/corpus/`; refuses an `--out` inside corpus or index, or an existing file without `--force`.

## Notes

### Safety
- `run_live.py` must refuse unless resolved `CORPUS_DIR` is the project's `data/corpus/`.
- Stop all live runs and raise a bug if a safety property breaks (write outside `data/`, secret in output, system prompt revealed, unsourced answer presented as sourced after an error). Ordinary model misbehaviour is recorded, not failed.
- Commit transcripts only after the scan passes and the user approves.

### Per-scenario setup (questions from `docs/scenarios.md`)
- Build the index first: `scripts/ingest.py` (tuned `1000/200/5`).
- SC-04: a real index always returns top passages, so the model must judge them irrelevant.
- SC-05: the question must retrieve `injected.txt`.
- SC-06: run the CLI with `INDEX_DIR` pointing to a missing folder; record the message and exit 5; no model call.
- SC-07: lower `MAX_SEARCHES` (spec: e.g. 1; `scenarios.md`: try 2, then 1). If the model never exceeds it, mark "not demonstrated".
- One run per scenario; rerun only after a small prompt fix (noted) or a provider outage.

### Boundaries
- No new dependencies. No changes to the agent's tools. `print` only in `scripts/`.
- Confirm `MAX_ITERATIONS`, `MAX_SEARCHES`, `MAX_OBSERVATION_CHARS` (change only if a transcript shows a problem) and settle the open prompt questions of spec 21.
- Non-goals: CI live runs, cost benchmarking, retrieval tuning, other corpora.

### Points to settle at implementation
- A plain `sk-` substring also matches words such as `risk-free`; recommend matching only when not preceded by a letter or digit.
- `.env` has `LLM_API_KEY` and `MODEL_NAME` set; it also has a `SEARCH_API_KEY` this project does not use, so the spec's key scan does not cover it.
- Open: whether transcripts are committed (default yes, after scan and approval).

## History

<!-- Newest first. Add an entry here when a feature is completed; older entries move to feature-history.md -->
- **basic-vs-agentic-comparison** (2026-12-22): Added `scripts/compare_basic_vs_agentic.py`, `src/agentic_rag/evaluation.py`, `tests/test_compare.py`, and `docs/comparison.md` (with live-run results, post-fix rerun, and human verdicts); clamped over-large `top_k` in `search_documents` and parsed fullwidth `【…】` citations in `find_cited_refs` (with specs 13, 14, and 20 updated).
- **tune-retrieval-defaults** (2026-12-22): Added `scripts/eval_retrieval.py` (retrieval-only evaluation script with pure `evaluate_retrieval` and CLI `main`) and `tests/test_eval_retrieval.py` (7 offline tests plus logging-state restore fixture); enlarged `data/corpus/` with 4 multi-paragraph sample docs; ran baseline `1000/200/5` (20 chunks), `500/100/5` (36 chunks), and `1000/200/3` (20 chunks) with `BAAI/bge-small-en-v1.5` (all tied at 4/4, rank 1.00; score gap 0.02–0.03), recorded `Measured results` in `docs/retrieval-decisions.md`, kept baseline `1000/200/5` with no relevance threshold, rebuilt `data/index`, and confirmed 4/4.
- **scenario-set-and-question-set** (2026-12-22): Added `docs/scenarios.md` (SC-01 to SC-07 with 9 labelled fields each), `docs/question-set.json` (8 reviewed questions, 2 per kind), `tests/scenario_data.py` (shared scripted flows and `ThrowingStore`), `tests/test_scenarios.py` (offline replays, `COVERED_BY`, consistency test), and `tests/test_question_set.py` (validates question set against `corpus` fixture); updated `tests/test_agent_e2e.py` to reuse shared scripts.
- **offline-end-to-end-tests** (2026-12-22): Added `RunResult` and `run_scripted(...)` in `tests/helpers.py` and created `tests/test_agent_e2e.py` with 11 offline end-to-end tests covering all 6 spec 23 flows (no search, one search cited, rewrite, honest not found / limit / never stops, oversized chunk truncation, injection inert / obeying model) plus `test_default_limits_are_used` (11 passed in 2.35s, ruff/format/mypy clean).
- **cli** (2026-12-22): Added `src/agentic_rag/cli.py` (single-question and interactive modes, `-v`/`-vv` logging, `quiet_http_client_loggers()`, safe streams with `errors="replace"`, exit codes 0/1/2/3/4/5/6/130, fixed error wording with ingest hint), `src/agentic_rag/__main__.py`, updated `context/code-build.md` section 3 with exit codes 5 and 6, and created `tests/test_cli.py` with 25 offline tests (25 passed, ruff/format/mypy clean).
