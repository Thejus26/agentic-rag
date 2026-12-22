# Current Feature

<!-- Loaded by /feature load -->

## Status

Not Started

## Goals

<!-- Measurable criteria and deliverables for the feature -->

## Notes

<!-- Design constraints, module boundaries, API behavior, or tool-schema requirements -->

## History

<!-- Newest first. Add an entry here when a feature is completed; older entries move to feature-history.md -->
- **live-runs** (2026-12-22): Added `scripts/run_live.py`, `scripts/scan_transcripts.py`, `tests/test_live_llm.py`, `tests/test_run_live.py`, `tests/test_scan_transcripts.py`, `docs/transcripts/SC-01..SC-07-*.md`, and `docs/transcripts/README.md`; verified zero findings with `scan_transcripts.py`, fixed `Message.tool_requests` / `Message.tool_call_id` formatting in `run_live.py`, and refactored `test_live_cli_smoke` to avoid exposing `.env` values in tracebacks.
- **basic-vs-agentic-comparison** (2026-12-22): Added `scripts/compare_basic_vs_agentic.py`, `src/agentic_rag/evaluation.py`, `tests/test_compare.py`, and `docs/comparison.md` (with live-run results, post-fix rerun, and human verdicts); clamped over-large `top_k` in `search_documents` and parsed fullwidth `【…】` citations in `find_cited_refs` (with specs 13, 14, and 20 updated).
- **tune-retrieval-defaults** (2026-12-22): Added `scripts/eval_retrieval.py` (retrieval-only evaluation script with pure `evaluate_retrieval` and CLI `main`) and `tests/test_eval_retrieval.py` (7 offline tests plus logging-state restore fixture); enlarged `data/corpus/` with 4 multi-paragraph sample docs; ran baseline `1000/200/5` (20 chunks), `500/100/5` (36 chunks), and `1000/200/3` (20 chunks) with `BAAI/bge-small-en-v1.5` (all tied at 4/4, rank 1.00; score gap 0.02–0.03), recorded `Measured results` in `docs/retrieval-decisions.md`, kept baseline `1000/200/5` with no relevance threshold, rebuilt `data/index`, and confirmed 4/4.
- **scenario-set-and-question-set** (2026-12-22): Added `docs/scenarios.md` (SC-01 to SC-07 with 9 labelled fields each), `docs/question-set.json` (8 reviewed questions, 2 per kind), `tests/scenario_data.py` (shared scripted flows and `ThrowingStore`), `tests/test_scenarios.py` (offline replays, `COVERED_BY`, consistency test), and `tests/test_question_set.py` (validates question set against `corpus` fixture); updated `tests/test_agent_e2e.py` to reuse shared scripts.
- **offline-end-to-end-tests** (2026-12-22): Added `RunResult` and `run_scripted(...)` in `tests/helpers.py` and created `tests/test_agent_e2e.py` with 11 offline end-to-end tests covering all 6 spec 23 flows (no search, one search cited, rewrite, honest not found / limit / never stops, oversized chunk truncation, injection inert / obeying model) plus `test_default_limits_are_used` (11 passed in 2.35s, ruff/format/mypy clean).
