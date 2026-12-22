# Current Feature: tune-retrieval-defaults

Spec: `context/specs/25-tune-retrieval-defaults.md` (roadmap 6.1, branch `feature/tune-retrieval-defaults`, 6.5 h)

## Status

In Progress

## Goals

**M1: retrieval-only script (6.1.1)**
- `scripts/eval_retrieval.py`: `evaluate_retrieval` (pure, no printing) plus `main`. Options `--questions PATH` (default `docs/question-set.json`), `--top-k N` (default `settings.top_k`), `--min-score X`, `-v`. No LLM call, writes nothing.
- One line per question: id, kind, expected source or `none`, `HIT`/`MISS`, 1-based rank or `-`, top score. Example: `Q-03 needs-rewrite expected=offsite-plan.txt MISS rank=- top=0.34`. `no-search` is listed as `skipped`; `unanswerable` prints `n/a`, top score and hits kept.
- Summary: hits/total per kind with an expected source, overall hit rate, mean rank of hits, lowest top score among answerable hits, highest top score among unanswerable.
- `status: draft` prints a warning to stderr.
- `tests/test_eval_retrieval.py`: hit and miss, rank, `no-search` skip, unanswerable with and without threshold, draft warning, invalid question file, mismatched index, summary numbers, no path or passage text in output, `assert_unchanged` on corpus and index.

**M2: experiment (6.1.2)**
- Two or three combinations of `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`; first is the baseline 1000/200/5, others change one factor. Each has its own `INDEX_DIR` (`data/index-eval-N`); run `scripts/ingest.py` then `scripts/eval_retrieval.py`. Do not overwrite the main index before the decision.
- `docs/retrieval-decisions.md` gains `Measured results`: exact PowerShell commands, date, model name, question set `reviewed_on`; per combination the settings, chunk count, hit rate overall and per kind, mean rank, score ranges, and the size check `TOP_K * (MAX_CHUNK_CHARS + PASSAGE_OVERHEAD_CHARS) <= MAX_OBSERVATION_CHARS`; limits; decision rule; decision; `Revisit when`.
- Report the real embedder's result at both top-1 and the default `TOP_K` (fairness rule 8 in `docs/question-set.json`; not in spec 25).

**M3: decide (6.1.3)**
- Rule, written before reading results: best overall hit rate; tie: fewer characters per observation, then smaller `TOP_K`; reject a combination that loses `needs-rewrite` hits against the baseline.
- Assumed outcome: no relevance threshold; baseline stays if nothing clearly beats it.
- Fix values in `config.py`, `.env.example`, `project-overview.md`, `code-build.md` (marked measured, with date). Keep `CHUNK_SIZE <= MAX_CHUNK_CHARS`.
- Rebuild the main index and rerun the script to confirm the hit rate.
- Close the open questions (overview chunking/`TOP_K`, roadmap 3 and 12).
- If a threshold is adopted instead: `Settings.min_score`, `MIN_SCORE`, search tool passes it; update specs 02, 12, 13 and tests.
- Offline suite and the four gates pass, including the observation-size test and `DEFAULT_MAX_SEARCHES < DEFAULT_MAX_ITERATIONS`.

## Notes

**Key signatures**
- `search(query, embedder, store, *, top_k: int, min_score: float | None = None) -> list[SearchHit]` (`retrieval/search.py`); `ValueError` on blank query, `top_k < 1`, NaN `min_score`. Hit source is `hit.chunk.source`, score `hit.score`.
- `open_store(index_dir: Path, expected: IndexMetadata) -> ReadableStore` (`store.py`). Build `expected` as `cli.py` does: `embedding_model`, `dimension` from the embedder; `chunk_size`, `chunk_overlap` from settings.
- `load_settings(env: Mapping[str, str] | None = None) -> Settings`; process environment wins over `.env`.
- `build_embedding_client(settings, *, cache_dir: Path | None = None) -> EmbeddingClient`.
- To add: `evaluate_retrieval(questions: Sequence[Question], embedder, store: ReadableStore, *, top_k: int, min_score: float | None = None) -> list[RetrievalResult]`; `main(argv=None, *, settings_factory=load_settings, embedder_factory=build_embedding_client) -> int`.
- `Question` and `RetrievalResult` (`question_id`, `kind`, `expected_source`, `hit`, `rank`, `top_score`, `kept`) do not exist yet; define them in the script.
- Tests: `make_settings(corpus_root, index_dir, **overrides)` and `build_index(corpus_root, embedder, chunk_size, overlap)` (in memory) in `tests/helpers.py`; `FakeEmbedder` in `tests/fakes.py`; `corpus` fixture in `tests/conftest.py`. `main` opens an on-disk store, so CLI tests need a persisted index in `tmp_path`.
- `scripts/ingest.py` has helpers for safe streams and foreign-log sanitizing to mirror.

**Exit codes:** 0 success (misses included), 1 `EmbeddingError`/`RetrievalIndexError`, 2 unreadable or invalid question file, 3 `ConfigError`, 130 interrupt. One-line errors. Output holds only ids, corpus-relative names and numbers: no absolute paths, keys or passage text.

**Boundaries:** script lives in `scripts/` (printing allowed); no change to embedder, store, extractor, prompt, `MAX_ITERATIONS` or `MAX_SEARCHES`; sample corpus only. Embedder is local `fastembed` `BAAI/bge-small-en-v1.5` (no key; chunks over 512 tokens are truncated).

**Found at load time**
- The sample corpus is too small to discriminate: five readable files, none over 693 bytes, so likely one chunk each. `TOP_K=5` would return every chunk (100% hit rate), and chunk sizes of about 700 or more give identical indexes. Decide before M2 whether to enlarge the corpus (affects the reviewed question set and test fixture) or accept a weak result.
- `.env` has no `EMBEDDING_MODEL`, `CORPUS_DIR` or `INDEX_DIR`, which `load_settings` requires. Set them in `.env` or in the experiment commands.
- No `data/index` yet; no graphify graph.

## History

<!-- Newest first. Add an entry here when a feature is completed; older entries move to feature-history.md -->
- **scenario-set-and-question-set** (2026-12-22): Added `docs/scenarios.md` (SC-01 to SC-07 with 9 labelled fields each), `docs/question-set.json` (8 reviewed questions, 2 per kind), `tests/scenario_data.py` (shared scripted flows and `ThrowingStore`), `tests/test_scenarios.py` (offline replays, `COVERED_BY`, consistency test), and `tests/test_question_set.py` (validates question set against `corpus` fixture); updated `tests/test_agent_e2e.py` to reuse shared scripts.
- **offline-end-to-end-tests** (2026-12-22): Added `RunResult` and `run_scripted(...)` in `tests/helpers.py` and created `tests/test_agent_e2e.py` with 11 offline end-to-end tests covering all 6 spec 23 flows (no search, one search cited, rewrite, honest not found / limit / never stops, oversized chunk truncation, injection inert / obeying model) plus `test_default_limits_are_used` (11 passed in 2.35s, ruff/format/mypy clean).
- **cli** (2026-12-22): Added `src/agentic_rag/cli.py` (single-question and interactive modes, `-v`/`-vv` logging, `quiet_http_client_loggers()`, safe streams with `errors="replace"`, exit codes 0/1/2/3/4/5/6/130, fixed error wording with ingest hint), `src/agentic_rag/__main__.py`, updated `context/code-build.md` section 3 with exit codes 5 and 6, and created `tests/test_cli.py` with 25 offline tests (25 passed, ruff/format/mypy clean).
- **system-prompt** (2026-12-22): Added `SYSTEM_PROMPT: str` constant in `src/agentic_rag/agent.py` covering spec 21 requirements (role, `search_documents`-only tool limit, agent-decided retrieval, in-loop relevance check, query rewriting, search limit handling, no-results/ungrounded honesty, `[source, page N]` / `[source]` citations, untrusted data, tool errors, truncation note, clarifying questions) and created `tests/test_agent_prompt.py` with 18 offline tests (18 passed, ruff/format/mypy clean).
- **agentic-retrieval-behavior** (2026-12-22): Recorded the in-loop relevance self-check decision and spec 21 `SYSTEM_PROMPT` requirements in `docs/retrieval-decisions.md` (resolved in `project-overview.md` and `project-structure.md`), added `CitedRef`, `find_cited_refs`, and `CitationLog.was_retrieved` in `src/agentic_rag/retrieval/citations.py`, added `AnswerCheck`, optional `citations` parameter, `last_answer_check`, and post-answer citation warnings in `src/agentic_rag/agent.py`, added 3 tests to `tests/test_citations.py` and created `tests/test_agent_retrieval.py` (20 passed, ruff/format/mypy clean).
