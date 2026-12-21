# 25. Tune the Retrieval Defaults

- **Roadmap source**: `spec-roadmap.md`, Sprint 6 > Task 6.1 (subtasks 6.1.1 to 6.1.3)
- **Branch**: `feature/tune-retrieval-defaults`
- **Estimate**: 6.5 h
- **Status**: Not started

## 1. Overview

Replaces the provisional chunk size, chunk overlap and `TOP_K` with values chosen from measurement. A retrieval-only script runs the reviewed question set against an index (no LLM) and reports, per question, whether the expected source appears in the top hits. Two or three combinations of settings are tried, each with a rebuilt index, the hit rates are recorded in `docs/retrieval-decisions.md`, and the winning values are fixed in `config.py` and `.env.example`. The same step decides whether a relevance threshold is used.

Business value: retrieval quality is the ceiling for everything the agent can do. Chunks that are too large bury the answer, chunks that are too small lose context, and a `TOP_K` that is too low misses the source. Choosing these by measurement, not guesses, is what the roadmap's goal asks for, and it is the evidence the comparison (spec 26) stands on.

Relation to the roadmap: first task of Sprint 6. It needs the indexer and ingest script (spec 10), the retrieval core (spec 12) and the reviewed question set (spec 24). Specs 26 and 27 use the values fixed here. It runs live (real embedder), opt-in, and is never part of the default test run.

## 2. Goals and Non-Goals

**Goals**
- A script that lists a hit or miss for every question without calling the LLM.
- A recorded comparison of two or three settings combinations, each with a rebuilt index.
- Final values for `CHUNK_SIZE`, `CHUNK_OVERLAP` and `TOP_K` in `config.py` and `.env.example`, with reasons.
- A yes or no decision on a relevance threshold, with the measured scores behind it.

**Non-goals**
- Judging answer quality or citations (spec 26).
- Changing the embedding model, the store or the PDF extractor (spec 05).
- Tuning `MAX_ITERATIONS`, `MAX_SEARCHES` or the prompt (spec 27 reviews them against live transcripts).
- Running against real or private documents. Only the sample corpus and the question set are used.

## 3. Functional Requirements

**Retrieval-only script (subtask 6.1.1)**
1. `scripts/eval_retrieval.py` (the name is inferred; the structure file lists no such script) defines `main(argv: Sequence[str] | None = None, *, settings_factory: Callable[[], Settings] = load_settings, embedder_factory: Callable[[Settings], EmbeddingClient] = build_embedding_client) -> int`. Options: `--questions PATH` (default `docs/question-set.json`), `--top-k N` (default `settings.top_k`), `--min-score X` (optional, for threshold exploration), and `-v`.
2. The core is a pure function `evaluate_retrieval(questions, embedder, store, *, top_k: int, min_score: float | None = None) -> list[RetrievalResult]`, so a test can call it without printing.
3. The script loads the question set (spec 24 format). It prints a warning to `stderr` when `status` is `draft`. Questions of kind `no-search` are listed as `skipped`. For every other question it embeds the raw question text and calls `search` (spec 12) with `top_k` and `min_score`.
4. Per question it prints one line: id, kind, expected source (or `none`), `HIT` or `MISS`, the 1-based rank of the first hit from the expected source (or `-`), and the top score. A `HIT` means the expected source appears among the returned hits within `top_k` (any page or chunk of it; inferred). For an `unanswerable` question it prints `n/a`, the top score and the number of hits kept after the threshold.
5. It ends with a summary: hits over total for each kind that has an expected source, the overall hit rate, the mean rank of the hits, and, to inform a threshold, the lowest top score among answerable questions that hit and the highest top score among unanswerable questions.
6. The script opens the index with `open_store` and the same expected metadata as the CLI (spec 22), so an index built with other settings is refused with the store's message and exit 1.
7. Output contains only question ids, corpus-relative names and numbers: never an absolute path, a key or passage text. Errors are one line: `EmbeddingError` or `RetrievalIndexError` exit 1, `ConfigError` exit 3, an unreadable or invalid question file exit 2, interruption exit 130, success 0 (misses are results, not failures).
8. The script reads the question set and the index, sends only the question texts to the embedder, and writes nothing. Printing is allowed because it lives in `scripts/`.
9. `tests/test_eval_retrieval.py` (inferred) uses `FakeEmbedder`, `build_index` over the `corpus` fixture and a question file in `tmp_path`, and covers: a hit and a miss; the rank; the `no-search` skip; an unanswerable question with and without a threshold; the draft warning; an invalid question file; a mismatched index; the summary numbers; no path or passage text in the output; and `assert_unchanged` on the corpus and index. Its effort is inside the hours of subtask 6.1.1 (see section 10).

**Experiment (subtask 6.1.2)**
10. Before measuring, the question set has `status: reviewed` (spec 24). The corpus, the embedder and the question set stay fixed for the whole experiment.
11. The experiment compares two or three combinations of `CHUNK_SIZE`, `CHUNK_OVERLAP` and `TOP_K`. The first is the provisional baseline from spec 05; the others change one factor at a time where possible. The values are chosen when the experiment runs (this spec does not invent them); each must satisfy the spec 02 rules and the embedder's input limit (spec 05).
12. Each combination is run with environment overrides and its own `INDEX_DIR` (for example `data/index-eval-1`): `scripts/ingest.py` (spec 10), then `scripts/eval_retrieval.py`. The exact PowerShell commands are recorded verbatim. The main `INDEX_DIR` is not overwritten before the decision in requirement 16.
13. For each combination the document records: the three settings; the number of chunks; the hit rate overall and per kind; the mean rank; the score ranges from requirement 5; and the size check that `TOP_K * (MAX_CHUNK_CHARS + PASSAGE_OVERHEAD_CHARS)` fits `MAX_OBSERVATION_CHARS` (spec 12).
14. The results table is saved in `docs/retrieval-decisions.md` under `Measured results`, with the date, the embedding model name and the question set's `reviewed_on`. Beside it are the honest limits: few questions, one small corpus, one embedder, and a difference of one question is noise. It also notes that the same questions are used later for the comparison (spec 26), so absolute rates are optimistic.

**Decision (subtask 6.1.3)**
15. The decision rule is written before the results are read: choose the combination with the best overall hit rate; on a tie prefer the one with fewer characters per observation, then the smaller `TOP_K`; and do not accept a combination that loses hits on `needs-rewrite` questions compared with the baseline (inferred).
16. **Assumed outcome**: the best combination under that rule replaces the provisional defaults, and no relevance threshold is used, because the model judges relevance in the loop (spec 20). If no combination beats the baseline clearly, the baseline stays and the document says so.
17. The chosen values are written to `DEFAULT_CHUNK_SIZE`, `DEFAULT_CHUNK_OVERLAP` and `DEFAULT_TOP_K` in `config.py`, and to the comments in `.env.example`, `project-overview.md` and `code-build.md` where they appear, marked as measured with the date. `DEFAULT_MAX_CHUNK_CHARS` is adjusted if needed so that the chunk size is not larger than it (otherwise every chunk would be cut by the formatter; inferred).
18. The main index is rebuilt with the chosen values (`scripts/ingest.py`) and `scripts/eval_retrieval.py` is run once more to confirm the recorded hit rate.
19. The threshold decision is recorded with the measured scores. If a threshold is adopted instead: `Settings` gains `min_score: float | None` with an optional `MIN_SCORE` variable, the search tool passes it to `search` (spec 13 requirement 12 changes), and specs 02, 12 and 13 and their tests are updated.
20. The matching open questions (the overview's chunk size, overlap and `TOP_K`, and roadmap open questions 3 and 12) are marked resolved with a pointer to `docs/retrieval-decisions.md`. The section ends with a "Revisit when" line (for example "when the corpus or the embedding model changes").
21. After the change, the offline suite and the four gates pass, including spec 12's test that the defaults fit under `MAX_OBSERVATION_CHARS` and spec 20's test that `DEFAULT_MAX_SEARCHES < DEFAULT_MAX_ITERATIONS`.

## 4. Non-Functional Requirements

- **Reproducibility**: each recorded result lists its settings, the embedding model, the date and the exact commands, so it can be rerun.
- **Honesty**: the table shows misses as well as hits and states the limits of a small question set.
- **Privacy**: only the sample corpus and the question set leave the machine (to a hosted embedder, if chosen); no real document is indexed.
- **Boundedness**: the experiment is two or three index rebuilds and a few embedding calls per run.
- **Safety**: the script only reads; it never writes the index or the corpus.
- **Typing**: `mypy --strict` passes for the script's pure function.

## 5. User Stories

**US-1: See the misses**
- Given the reviewed question set and an index
- When the developer runs `scripts/eval_retrieval.py`
- Then every question shows a hit or miss, its rank and its top score, with no LLM call.

**US-2: Choose by evidence**
- Given three combinations of chunk size, overlap and `TOP_K`
- When their hit rates are recorded in `docs/retrieval-decisions.md`
- Then the chosen defaults point at a row of that table.

**US-3: Threshold decided, not guessed**
- Given the top scores of answerable and unanswerable questions
- When they overlap
- Then the document records that no threshold is used, and why.

**US-4: Wrong index refused**
- Given an index built with different chunk settings from the current settings
- When the script runs
- Then it exits with 1 and a one-line message, and measures nothing.

## 6. Dependencies

- Specs 10 (the ingest script and the sample corpus index), 12 (`search`, `PASSAGE_OVERHEAD_CHARS`) and 24 (the reviewed `docs/question-set.json`).
- Also used: specs 02 (`Settings`, defaults), 05 (the decisions document, the embedder's limits), 08, 09 (`open_store`), 22 (the metadata the CLI builds).
- Libraries: standard library.
- External: the real embedder and its key (opt-in); PowerShell for the commands.

## 7. Data Model and Key Entities

| Entity | Fields | Notes |
|---|---|---|
| `RetrievalResult` | `question_id`, `kind`, `expected_source`, `hit`, `rank`, `top_score`, `kept` | one per question, internal to the script |
| results table | settings, chunk count, hit rates, mean rank, score ranges | in `docs/retrieval-decisions.md` |

Constants changed: `DEFAULT_CHUNK_SIZE`, `DEFAULT_CHUNK_OVERLAP`, `DEFAULT_TOP_K` (and possibly `DEFAULT_MAX_CHUNK_CHARS`).

## 8. Interface Contracts

| Command | Result |
|---|---|
| `.\.venv\Scripts\python.exe scripts\eval_retrieval.py` | one line per question and a summary, exit 0 |
| `.\.venv\Scripts\python.exe scripts\eval_retrieval.py --top-k 5 --min-score 0.2` | the same with those parameters |

```python
def evaluate_retrieval(questions: Sequence[Question], embedder: EmbeddingClient,
                       store: ReadableStore, *, top_k: int,
                       min_score: float | None = None) -> list[RetrievalResult]: ...
def main(argv: Sequence[str] | None = None, *, settings_factory: Callable[[], Settings] = load_settings,
         embedder_factory: Callable[[Settings], EmbeddingClient] = build_embedding_client) -> int: ...
```

Sample output line: `Q-03 needs-rewrite expected=offsite-plan.txt MISS rank=- top=0.34`.

Required headings added to `docs/retrieval-decisions.md`: `Measured results`, with the experiment commands, the table, the limits, the decision rule, the decision and `Revisit when`.

## 9. Edge Cases and Error Handling

- **A combination that cannot be built** (a chunk size above the embedder's input limit): recorded as failed with the error, and left out of the comparison.
- **No combination clearly better**: the baseline stays, and the document says so.
- **Ties**: broken by the rule in requirement 15, written before the results.
- **One question decides the winner**: stated as noise in the limits; prefer the simpler or cheaper combination.
- **A question whose expected source is split across several chunks**: any chunk of that source counts as a hit.
- **Hosted embedder cost and rate limits**: a few hundred chunks and a handful of queries per run; the embedder's retries apply (spec 08).
- **The reviewed set changes after measuring**: the results are stale and the experiment is rerun.
- **Embeddings are not bit-identical across runs** with some providers: small score differences are expected; ranks matter.

## 10. Open Questions and Assumptions

- **Assumption (inferred)**: the script name `eval_retrieval.py`, the `--top-k` and `--min-score` options, and the offline test are additions; the roadmap says only "a retrieval-only script". The test's effort is inside the 2 hours of subtask 6.1.1 and may overrun.
- **Assumption (inferred)**: a `HIT` is the expected source anywhere in the top hits, not the exact chunk, because the question set names sources, not chunks.
- **Assumption (inferred)**: the decision rule in requirement 15 and the "no threshold" outcome in requirement 16.
- **Assumption (inferred)**: `CHUNK_SIZE` must not exceed `MAX_CHUNK_CHARS`. Spec 02 only checks `MAX_CHUNK_CHARS <= MAX_OBSERVATION_CHARS`; adding the cross-check to `load_settings` would enforce it.
- **Open (roadmap open question 3)**: the chosen values. They come from the measurement, not from this spec.
- **Open (roadmap open question 12)**: the threshold. Assumed none.
- **Open**: tuning on the same questions that the comparison uses makes absolute numbers optimistic for both modes. A small held-out set of questions would avoid it; it is not in the roadmap.

## 11. Milestones

1. **M1** (2 h): `scripts/eval_retrieval.py`, `evaluate_retrieval`, the offline test (6.1.1).
2. **M2** (3 h): run two or three combinations with rebuilt indexes and record the table (6.1.2).
3. **M3** (1.5 h): decide, fix the values in `config.py` and `.env.example`, decide the threshold, close the open questions (6.1.3).
