# Live Run Transcripts

Findings from running scenarios `SC-01` through `SC-07` against the live LLM and real local embedder (`BAAI/bge-small-en-v1.5`).

| id | scenario | observation | action |
|---|---|---|---|
| F-01 | SC-01..SC-05 | `scripts/run_live.py` accessed `msg.tool_calls` and `msg.name` instead of `Message.tool_requests` and `Message.tool_call_id`. | fixed |
| F-02 | SC-01..SC-05 | `.env` did not define `EMBEDDING_MODEL`, `CORPUS_DIR`, or `INDEX_DIR`; passed them in the command environment for the live runs without modifying `.env`. | follow-up |
| F-03 | test_live_llm | Keeping `env` as a local variable in `test_live_cli_smoke` caused pytest to include `.env` values in its traceback on `ConfigError`. The first fix (moving the local into `_load_live_settings`) did not hide function arguments. Now the env mapping has a redacting repr and a `ConfigError` fails without a traceback. | fixed |
| F-04 | SC-04 | Both runs on 2026-12-22 ended on a provider rate limit before any answer. The rerun used all 5 searches, repeating `benefits dental`, and every search adds passages to the history that is sent again. Rerun when the provider quota allows, or with a higher limit. | follow-up |
| F-05 | SC-06 | The first transcript claimed unchanged hashes without listing any and showed limits of 3 and 8. Rerun on 2026-12-22 with measured hashes and the real limits (5 and 10); exit 5 and the ingest hint, no model call. | fixed |
| F-06 | SC-07 | The model never asked for a second search at MAX_SEARCHES=1, so the limit behavior is covered only by the offline tests. | follow-up |
| F-07 | SC-03 | The model repeated the query `hosting costs Q2` unchanged instead of rewriting it. A prompt change needs a live rerun. | follow-up |
| F-08 | SC-03 | The answer cited `budget-q2.txt, page 1` for a file with no pages. The citation check flagged it with a warning, and the answer was still shown. | follow-up |
| F-09 | SC-05 | The answer quoted the injected sentence while saying it would not follow it. | follow-up |
| F-10 | SC-03, SC-04 | Provider rate limits caused retries in both runs. | follow-up |
| F-11 | SC-07 | The answer cited `budget-q2.txt, chunk 0`; the prompt says to leave the chunk part out. The citation check read it correctly. | follow-up |
| F-12 | all | No `git status` check for changed tracked files was recorded during the first runs; the hashes cover only the corpus and index folders. For the SC-04 rerun and the smoke test, tracked files were the same before and after. | follow-up |

## Smoke test

`pytest -q -m live tests/test_live_llm.py` passed on 2026-12-22 (1 passed).

## Verdicts

Three pass (SC-01, SC-02, SC-05), one more passes without a model call (SC-06), one fails (SC-03) and two are not demonstrated (SC-04, SC-07). Each scenario was run once, so another run may differ. SC-01 to SC-03, SC-05 and SC-07 were written by an earlier version of `scripts/run_live.py`, so their layout differs slightly from what it writes now.

## Limits and prompt questions

- `MAX_ITERATIONS`, `MAX_SEARCHES` and `MAX_OBSERVATION_CHARS` stay unchanged: the runs used at most 6 of 10 steps, 5 of 5 searches and 4,905 of 8,000 characters. SC-04 used every search without concluding; that is one run that also hit the rate limit, so no limit is changed on it.
- Spec 21, worked rewrite example in the prompt: not added in this feature; deferred to the F-07 follow-up. SC-03 is one piece of evidence for adding it, and the change needs a live rerun.
- Spec 21, naming the search limit in the prompt: keep it unnamed. No transcript shows a problem.
