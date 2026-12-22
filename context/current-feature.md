# Current Feature: documentation-and-closeout

<!-- Loaded by /feature load -->

## Status

In Progress

## Goals

Spec: `context/specs/28-documentation-and-closeout.md` (roadmap Task 6.4). Branch: `docs/documentation-and-closeout`. Estimate 7.5 h.

1. **M1, `README.md` (6.4.1)**: keep title, level, goal and "You'll learn"; remove `(fill in as you build)`. Add Setup, Ingest, Usage (single question, interactive, `-v`, `-vv`, exit codes), Sample corpus, Safety model, Privacy warning (FR5), "Notes: what failed / what I learned" (5+ entries: what happened, why, what I did) and Known limits (all of FR7; keep the vector store memory entry). Tell the user to point `CORPUS_DIR` only at documents they are willing to send to the providers (FR8).
2. **M2, context sync (6.4.2)**: `project-overview.md` (status, open questions resolved with pointers, final stack), `project-structure.md`, `code-build.md`, `coding-standards.md`, `current-feature.md`, `feature-history.md`, `spec-roadmap.md` (ticks, Open Questions) and each spec's `Status`.
3. **M2, reconciliation list (FR11)**: `build_default_registry` signature, location of `clean_text`, `ReadableStore` and `SearchBudget`, `retrieval/citations.py` additions, `MAX_QUERY_CHARS`, `EMBEDDING_BATCH_SIZE`, `min_score`, the scripts, `tests/helpers.py` and `tests/scenario_data.py`. Each ticked in the PR.
4. **M3, agent configuration (6.4.3)**: both `python-standards.md` rules, both `code-scanner` definitions, `CLAUDE.md`, `AGENTS.md`; reconcile the "enclosing git repository" sentence (also in `ai-interaction.md` and both `build.md`).
5. **M4, fresh clone (6.4.4)**: new `.venv`; `pytest -q`, `ruff check .`, `ruff format --check .`, `mypy src` all pass; `git ls-files` has no `.env`, `.venv/`, `data/`, caches or `graphify-out/`; `git status` clean. If a gate fails, fix and repeat from the start.

### Key facts from the code
- Exit codes (`cli.py`): `EXIT_OK=0`, `EXIT_LLM_ERROR=1`, `EXIT_USAGE=2`, `EXIT_CONFIG=3`, `EXIT_MAX_STEPS=4`, `EXIT_INDEX=5`, `EXIT_EMBEDDING=6`, `EXIT_INTERRUPTED=130`.
- `config.py`: `EMBEDDING_BATCH_SIZE = 32`, `MAX_QUERY_CHARS = 500`.
- `clean_text(text: str, max_chars: int) -> str` is in `text.py`; `ReadableStore` in `store.py`; `SearchBudget` in `tools/search_documents.py`; `build_default_registry` in `tools/__init__.py`.
- `min_score` is a parameter in `retrieval/search.py`; the tool passes `None` (no threshold adopted).
- Source modules to check against the layouts: `evaluation.py`, `text.py`, `ingest/discover.py`, `retrieval/format.py`, `retrieval/search.py`.

## Notes

- Documentation only, plus small corrections found while syncing. No features, CI, Docker or new dependencies; experiments are not re-run.
- If documents disagree, the code and `project-overview.md` win. Check every claim in the notes against the file it cites.
- **Fresh-clone blocker**: the committed `scripts/run_live.py` imports `prepare_doc_chunks`, but the committed `indexer.py` still defines `_prepare_doc_chunks`. The rename is uncommitted in `src/agentic_rag/ingest/indexer.py` and must be committed before M4.
- `spec-roadmap.md` has 114 unticked boxes and none ticked, and most specs still say `Not started`: verify against code and history before ticking; never move a status backward.
- `.claude/` and `.agents/` are git-ignored: M3 edits there do not reach the commit or the clone.
- Editing `code-scanner` files: rewrite the whole frontmatter from the first line (a hook rejects partial edits).
- M4 needs the work committed, which needs the user's approval. Remote: `origin` (GitHub).
- Open for the user: how to recreate the sample corpus on a clone (a `tests/` writer function reusing the corpus fixture, or `docs/sample-corpus/`); whether to tag a release. Transcripts are already committed.

## History

<!-- Newest first. Add an entry here when a feature is completed; older entries move to feature-history.md -->
- **live-runs** (2026-12-22): Added `scripts/run_live.py`, `scripts/scan_transcripts.py`, `tests/test_live_llm.py`, `tests/test_run_live.py`, `tests/test_scan_transcripts.py`, `docs/transcripts/SC-01..SC-07-*.md`, and `docs/transcripts/README.md`; verified zero findings with `scan_transcripts.py`, fixed `Message.tool_requests` / `Message.tool_call_id` formatting in `run_live.py`, and refactored `test_live_cli_smoke` to avoid exposing `.env` values in tracebacks.
- **basic-vs-agentic-comparison** (2026-12-22): Added `scripts/compare_basic_vs_agentic.py`, `src/agentic_rag/evaluation.py`, `tests/test_compare.py`, and `docs/comparison.md` (with live-run results, post-fix rerun, and human verdicts); clamped over-large `top_k` in `search_documents` and parsed fullwidth `【…】` citations in `find_cited_refs` (with specs 13, 14, and 20 updated).
- **tune-retrieval-defaults** (2026-12-22): Added `scripts/eval_retrieval.py` (retrieval-only evaluation script with pure `evaluate_retrieval` and CLI `main`) and `tests/test_eval_retrieval.py` (7 offline tests plus logging-state restore fixture); enlarged `data/corpus/` with 4 multi-paragraph sample docs; ran baseline `1000/200/5` (20 chunks), `500/100/5` (36 chunks), and `1000/200/3` (20 chunks) with `BAAI/bge-small-en-v1.5` (all tied at 4/4, rank 1.00; score gap 0.02–0.03), recorded `Measured results` in `docs/retrieval-decisions.md`, kept baseline `1000/200/5` with no relevance threshold, rebuilt `data/index`, and confirmed 4/4.
- **scenario-set-and-question-set** (2026-12-22): Added `docs/scenarios.md` (SC-01 to SC-07 with 9 labelled fields each), `docs/question-set.json` (8 reviewed questions, 2 per kind), `tests/scenario_data.py` (shared scripted flows and `ThrowingStore`), `tests/test_scenarios.py` (offline replays, `COVERED_BY`, consistency test), and `tests/test_question_set.py` (validates question set against `corpus` fixture); updated `tests/test_agent_e2e.py` to reuse shared scripts.
- **offline-end-to-end-tests** (2026-12-22): Added `RunResult` and `run_scripted(...)` in `tests/helpers.py` and created `tests/test_agent_e2e.py` with 11 offline end-to-end tests covering all 6 spec 23 flows (no search, one search cited, rewrite, honest not found / limit / never stops, oversized chunk truncation, injection inert / obeying model) plus `test_default_limits_are_used` (11 passed in 2.35s, ruff/format/mypy clean).
