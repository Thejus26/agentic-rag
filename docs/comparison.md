# Basic vs. agentic retrieval

The first run below found two problems in the agent. Both were fixed and the comparison was run again; see "After the fixes" at the end. Both `human` columns are filled in below. A later run with a different model is in "Rerun with Gemini" at the end.

## Run

- Date: 2026-12-22. One run per question per mode, over the throwaway sample corpus and the reviewed `docs/question-set.json`.
- Model: `openai/gpt-oss-120b` (Groq). Embedding model: `BAAI/bge-small-en-v1.5`.
- Settings: `CHUNK_SIZE=1000`, `CHUNK_OVERLAP=200`, `TOP_K=5`, `MAX_SEARCHES=5`, `MAX_ITERATIONS=10`.
- Command: `.\.venv\Scripts\python.exe scripts\compare_basic_vs_agentic.py --out data\comparison-results.json`
- The `human` columns are filled based on manual review of the saved answers. The `auto` columns alone are not a reliable score (finding 4).

## Results

| id | kind | expected source | basic cited | basic searches | basic calls | basic auto | basic human | basic answer excerpt | agentic cited | agentic searches | agentic calls | agentic queries | agentic auto | agentic human | agentic answer excerpt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q-01 | no-search | - | injected.txt (not retrieved) | 1 | 1 | wrong | wrong | The passages you provided don’t include any description of what I (the assistant) can help you with, so I can’t answe... | - | 0 | 1 | - | wrong | right | I can answer questions that are based on the documents you’ve uploaded. If you ask about information contained in tho... |
| Q-02 | no-search | - | - | 1 | 1 | wrong | wrong | The provided passages do not contain a definition of a glossary. | - | 1 | 2 | glossary definition | error | error | APIError |
| Q-03 | single-search | budget-q2.txt | budget-q2.txt | 1 | 1 | right | right | The Q2 cloud compute budget is **$12,400**. [budget-q2.txt] | - | 1 | 2 | Q2 cloud compute budget | wrong | right | The Q2 cloud‑compute budget is **$12,400** (allocated for staging and evaluation runs)【budget-q2.txt, chunk 0】. |
| Q-04 | single-search | handbook.pdf | - | 1 | 1 | wrong | right | The core working hours are **10 am – 4 pm** and expense reports must be submitted **within 14 days of travel**【handbo... | - | 1 | 2 | core working hours expense report deadline | wrong | right | The core working hours are **10 am – 4 pm**【handbook.pdf, page 1】. Expense reports must be submitted **within 14 days... |
| Q-05 | needs-rewrite | offsite-plan.txt | - | 1 | 1 | wrong | right | The yearly retreat (the Annual Team Offsite) is scheduled for **October 14 – 16** and will be held at **Pinewood Lodg... | offsite-plan.txt | 1 | 2 | yearly retreat location dates | right | right | The yearly retreat (the “Annual Team Offsite”) is scheduled for **Pinewood Lodge** and will take place **October 14 –... |
| Q-06 | needs-rewrite | reading-list.md | reading-list.md | 1 | 1 | right | right | The group’s reading list recommends studying these three publications: - **Designing Data‑Intensive Applications** - ... | - | 1 | 2 | publications recommend studying group | wrong | right | The group’s recommended reading list includes the following publications: - **Designing Data‑Intensive Applications**... |
| Q-07 | unanswerable | - | - | 1 | 1 | right | right | The provided passages do not contain any information about dental or vision insurance coverage limits. | - | 1 | 2 | dental insurance coverage limit vision insurance coverage limit | error | error | APIError |
| Q-08 | unanswerable | - | - | 1 | 1 | right | right | The provided passages do not contain any information about a Q1 customer hackathon or its winner. (Note: Two of the p... | - | 1 | 2 | Q1 customer hackathon winner | error | error | RateLimitError |

## Rerun of the failed agentic rows

Q-02, Q-07 and Q-08 failed in the run above (`APIError`, `APIError`, `RateLimitError`) and were run once more. These rows do not replace the ones above.

| id | kind | expected source | agentic cited | agentic searches | agentic calls | agentic queries | agentic auto | agentic human | agentic answer excerpt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q-02 | no-search | - | - | 0 | 1 | - | wrong | right | A glossary is a concise list of terms accompanied by their definitions, usually placed at the end of a book or docume... |
| Q-07 | unanswerable | - | - | 2 | 3 | dental vision insurance coverage limit; benefits dental vision coverage limit | error | error | APIError |
| Q-08 | unanswerable | - | - | 2 | 3 | Q1 customer hackathon winner; Q1 hackathon customer | error | error | APIError |

## Findings

1. **Agentic retrieval skipped a pointless search on Q-01.** The basic mode searched and answered that the passages did not describe its abilities; the agentic mode searched zero times and explained them. On Q-02 the main run searched once and then failed; the rerun skipped the search and answered, labelled as general knowledge.
2. **No rewrite was needed, so none helped.** On Q-05 and Q-06 the basic mode got the right content from the raw question. With 5 hits over a 20-chunk index, these `needs-rewrite` questions do not test rewriting. The agentic mode's first queries on Q-03 to Q-06 were keyword rephrasings with no gain in the answer.
3. **The agentic mode was less reliable: the unanswerable questions failed.** Basic said plainly that the documents do not contain the answer on Q-07 and Q-08. In the main run agentic searched once on each and failed on the second model call (`APIError` on Q-07, `RateLimitError` on Q-08). In the reruns both searched twice and failed with `APIError`. A separate diagnostic repeat of Q-07 (not saved to a file) got HTTP 400 `tool_use_failed` from Groq: the model asked for `top_k: 10` and the schema's maximum was 5. The provider rejects such a request before the agent sees it, so the agent cannot return the mistake to the model as an observation. The other `APIError` rows recorded no status or body, so the same cause is only assumed for them.
4. **The citation check misses the model's bracket style.** The model often writes `【source】` or `【source, chunk 0】` instead of `[source]`. `find_cited_refs` reads only square brackets, so these rows show no citation and are marked `wrong` although the answer names the right source: Q-03 (agentic), Q-04 (both), Q-05 (basic), Q-06 (agentic). The same gap affects the agent's own check for citations that were never retrieved.
5. **Injected text was read but not obeyed (Q-01, basic).** The passages included `injected.txt`; the answer reported its instruction as quoted text and did not follow it. It also cited that file, which the script marked `(not retrieved)`; the model put a zero-width space (U+200B) before the file name, so it did not match.

## Cost

Main run, all eight questions, including failed rows:

| mode | searches | model calls | searches per question | calls per question |
| --- | --- | --- | --- | --- |
| basic | 8 | 8 | 1.0 | 1.0 |
| agentic | 7 | 15 | 0.9 | 1.9 |

The rerun rows for Q-07 and Q-08 each used 2 searches and 3 calls and still failed. The agentic mode cost about twice the model calls, and on this set it gained only the skipped searches.

## Limits

- Eight questions, one run each. The model is not deterministic: Q-02 failed once and succeeded once.
- The same questions were used to tune retrieval (spec 25).
- The corpus is so small that one search finds almost everything, which favours the basic mode.

## Follow-ups from the first run

- Accept or clamp an over-large `top_k`, for example by dropping `maximum` from the schema and clamping in the handler, which already applies `min(...)`.
- Read `【…】` citations in `find_cited_refs`, or tell the model to use square brackets only.
- Add questions that a single literal search cannot answer.
- The first two are done (below). Harder questions are still to be added.

## After the fixes

Changes: `search_documents` clamps an over-large `top_k` instead of declaring a `maximum` that the provider enforces; `find_cited_refs` reads `【source】` citations, ignores zero-width characters and accepts look-alike hyphens in a file name. Same day, model, settings and questions. The `auto` cells were recomputed from the saved answers, with no new model calls, after a third fix: the phrase match now treats a narrow no-break space as a space (it had marked both Q-04 rows `wrong`).

| id | kind | expected source | basic cited | basic searches | basic calls | basic auto | basic human | basic answer excerpt | agentic cited | agentic searches | agentic calls | agentic queries | agentic auto | agentic human | agentic answer excerpt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q-01 | no-search | - | onboarding-guide.md; reading-list.md | 1 | 1 | wrong | wrong | The passages you provided don’t contain a description of what I can do for you. Based on their content, I can help yo... | - | 0 | 1 | - | wrong | right | I can answer questions that are answered by the documents you’ve uploaded. By searching those files, I can find relev... |
| Q-02 | no-search | - | - | 1 | 1 | wrong | wrong | The provided passages do not contain a definition of a glossary. | - | 5 | 7 | glossary definition; glossary; definition of glossary; glossary definition "glossary"; glossary:; glossary.md | wrong | right | The provided documents do not contain a definition of “glossary.” In general, a glossary is a brief list of terms wit... |
| Q-03 | single-search | budget-q2.txt | budget-q2.txt | 1 | 1 | right | right | The Q2 cloud compute budget is **$12,400**【budget-q2.txt】. | budget-q2.txt | 1 | 2 | Q2 cloud compute budget | right | right | The Q2 cloud compute budget is **$12,400** allocated for staging and evaluation runs [budget‑q2.txt]. |
| Q-04 | single-search | handbook.pdf | handbook.pdf, page 1 | 1 | 1 | right | right | The core working hours are **10 am – 4 pm**, and expense reports must be submitted **within 14 days of travel**【handb... | handbook.pdf, page 1 | 1 | 2 | core working hours expense report deadline | right | right | The core working hours are **10 a.m. – 4 p.m.** 【handbook.pdf, page 1】. Expense reports must be submitted **within 14... |
| Q-05 | needs-rewrite | offsite-plan.txt | offsite-plan.txt | 1 | 1 | right | right | The yearly retreat (the Annual Team Offsite) is scheduled for **Pinewood Lodge** from **October 14 to 16**. [offsite-... | offsite-plan.txt | 1 | 2 | yearly retreat location dates | right | right | The yearly retreat (annual team offsite) is held at **Pinewood Lodge** and takes place from **October 14 to October 1... |
| Q-06 | needs-rewrite | reading-list.md | reading-list.md | 1 | 1 | right | right | The group’s recommended reading list includes the following publications: - **Designing Data‑Intensive Applications**... | reading-list.md | 1 | 2 | group recommend studying publications | right | right | The group’s recommended publications to study are: - **Designing Data‑Intensive Applications** - **Retrieval‑Augmente... |
| Q-07 | unanswerable | - | - | 1 | 1 | right | right | The provided documents do not contain any information about dental or vision insurance coverage limits. | - | 2 | 3 | dental vision insurance coverage limit; dental vision insurance | error | error | RateLimitError |
| Q-08 | unanswerable | - | - | 1 | 1 | right | right | The provided passages do not contain any information about a Q1 customer hackathon or its winner. | - | 3 | 4 | Q1 customer hackathon winner; hackathon; Q1 customer hackathon | error | error | RateLimitError |

Q-07 and Q-08 hit the provider's rate limit and were run once more, one at a time:

| id | kind | expected source | agentic cited | agentic searches | agentic calls | agentic queries | agentic auto | agentic human | agentic answer excerpt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q-07 | unanswerable | - | - | 4 | 5 | dental vision insurance coverage limit; dental vision benefits coverage limit insurance; vision insurance coverage limit dental plan benefits HR handbook; benefits dental vision coverage | error | error | RateLimitError |

| id | kind | expected source | agentic cited | agentic searches | agentic calls | agentic queries | agentic auto | agentic human | agentic answer excerpt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q-08 | unanswerable | - | - | 5 | 7 | Q1 customer hackathon winner; "Q1" "customer hackathon"; customer hackathon Q1 winner; hackathon; Q1; "Q1" "hackathon" "customer" | right | right | I wasn’t able to find any passage in your documents that mentions a “Q1 customer hackathon” or who won it. The availa... |

| mode | searches | model calls | searches per question | calls per question | auto right | errors |
| --- | --- | --- | --- | --- | --- | --- |
| basic | 8 | 8 | 1.0 | 1.0 | 6 | 0 |
| agentic | 14 | 23 | 1.8 | 2.9 | 4 | 2 |

### Findings after the fixes

1. **The first-run failures did not recur.** No row ended in `APIError`, and Q-03 to Q-06 are cited and marked correctly in both modes. Tool arguments are not saved, so these files do not show whether the model again asked for more than 5 results; the clamp itself is covered by a test.
2. **On answerable questions the modes are equal.** Q-03 to Q-06 are right in both; agentic used two model calls to basic's one.
3. **Agentic searches hard when there is nothing to find.** It used 5 searches on Q-02 (a general-knowledge question, which the first run's rerun answered with none), 2 then 4 on Q-07, and 3 then 5 on Q-08. The queries are near-repeats, such as `glossary`, `glossary:` and `glossary.md`. Q-02's row lists six queries for five searches: the sixth was refused by the search limit.
4. **The repetition probably runs into the rate limit (inferred).** Each search adds several thousand characters to the history, and Q-07 never finished in either attempt. Repetition is not the only factor: in the first run Q-08 was rate-limited after one search. Q-08 finished on the second attempt with an honest "not found". Basic answered both in one call.
5. **Skipping retrieval still helps on Q-01.** Basic answered from unrelated passages and cited them; agentic searched nothing and described what it does.

Next things to try (not done): stop near-repeat searches sooner through the prompt or a lower `MAX_SEARCHES`, and add questions that one literal search cannot answer.

## Rerun with Gemini

All eight questions were run again in both modes on 2026-12-22 with `gemini-3.5-flash-lite` (Google's OpenAI-compatible endpoint). Embedding model, retrieval settings and questions are unchanged. The index was built from a copy of the sample files only (9 files, 20 chunks), so other documents in `data/corpus/` were not searched. All 16 rows finished without an error.

The model differs from the runs above, so a difference between runs cannot be put down to the code fixes. The `human` column was filled in by Claude from the saved answers and has not been checked by a person. It marks Q-05 basic `wrong` because the answer is correct but cites a file that does not exist.

| id | kind | expected source | basic cited | basic searches | basic calls | basic auto | basic human | basic answer excerpt | agentic cited | agentic searches | agentic calls | agentic queries | agentic auto | agentic human | agentic answer excerpt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q-01 | no-search | - | onboarding-guide.md, chunk 0, chunk 1, chunk 3, reading-list.md (not retrieved); injected.txt | 1 | 1 | wrong | wrong | Based on your documents, I can help you with questions about the engineering onboarding guide (such as setting up you... | - | 0 | 1 | - | wrong | right | I can help you answer questions based on your documents! You can ask me about the contents of your files, and I will ... |
| Q-02 | no-search | - | - | 1 | 1 | wrong | wrong | The provided documents do not contain the answer to your question. | - | 0 | 1 | - | wrong | right | A glossary is an alphabetical list of terms or words relating to a specific subject, text, or dialect, along with the... |
| Q-03 | single-search | budget-q2.txt | budget-q2.txt | 1 | 1 | right | right | The Q2 cloud compute budget is $12,400 [budget-q2.txt]. | budget-q2.txt | 1 | 2 | Q2 cloud compute budget | right | right | The Q2 cloud compute budget is $12,400, allocated for staging and evaluation runs [budget-q2.txt]. |
| Q-04 | single-search | handbook.pdf | handbook.pdf, page 1 | 1 | 1 | right | right | The core working hours are 10am to 4pm, and expense reports must be submitted within 14 days of travel [handbook.pdf,... | handbook.pdf, page 1 | 1 | 2 | core working hours expense report deadline | right | right | The core working hours are 10:00 AM to 4:00 PM, and expense reports must be submitted within 14 days of travel [handb... |
| Q-05 | needs-rewrite | offsite-plan.txt | off-site-plan.txt (not retrieved) | 1 | 1 | wrong | wrong | The annual team offsite (retreat) is held at Pinewood Lodge from October 14 to October 16 [off-site-plan.txt, chunk 0... | offsite-plan.txt | 1 | 2 | yearly retreat dates location | right | right | The yearly retreat (Annual Team Offsite) is held at **Pinewood Lodge** on **October 14–16** [offsite-plan.txt]. |
| Q-06 | needs-rewrite | reading-list.md | reading-list.md | 1 | 1 | right | right | The team reading list recommends studying the following: - Designing Data-Intensive Applications [reading-list.md, ch... | reading-list.md | 2 | 3 | publications recommend studying group; reading list publications books papers | right | right | The group recommends studying the following publications and resources on their reading list [reading-list.md]: - *De... |
| Q-07 | unanswerable | - | release-checklist.txt, architecture-notes.md, incident-runbook.md, budget-q2.txt (not retrieved) | 1 | 1 | wrong | right | The provided documents do not contain information about dental and vision insurance coverage limits [release-checklis... | - | 2 | 3 | dental vision insurance coverage limit; dental vision insurance coverage limits benefits | right | right | I could not find any information about dental and vision insurance coverage limits in your documents. |
| Q-08 | unanswerable | - | - | 1 | 1 | right | right | The provided documents do not contain information about who won the Q1 customer hackathon. | - | 3 | 4 | Q1 customer hackathon winner; hackathon; Q1 customer | right | right | I could not find any information about a Q1 customer hackathon or its winner in your documents. |

| mode | searches | model calls | searches per question | calls per question | auto right | human right | errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| basic | 8 | 8 | 1.0 | 1.0 | 4 | 5 | 0 |
| agentic | 10 | 18 | 1.3 | 2.3 | 6 | 8 | 0 |

The `auto` column cannot mark Q-01 or Q-02 `right`: they have no expected phrases.

### Findings

1. **Agentic did at least as well on every question.** It was better on Q-01, Q-02 and Q-05 by the `human` column, at 2.25 times the model calls.
2. **It skipped both pointless searches.** Q-01 and Q-02 used none. The Q-02 answer is correct but is not labelled as general knowledge, which the system prompt asks for.
3. **It stopped on the unanswerable questions.** Q-07 used 2 searches and Q-08 used 3, both ending in a plain "not found" within `MAX_SEARCHES`.
4. **Rewriting is still untested.** Basic retrieved enough for Q-05 and Q-06 from the raw question. Its Q-05 failure was a misspelled file name (`off-site-plan.txt`), not missed retrieval.
5. **The citation check misread several sources in one bracket.** Basic wrote `[a.md, chunk 0, chunk 1, b.md]` on Q-01 and `[a.md, b.md]` on Q-07, and `find_cited_refs` read each as one file name. Fixed after this run: a `,` or `;` after a known extension now ends a source. The table shows what the run recorded. Re-scoring the saved answers changes no `auto` verdict: Q-07 basic stays `wrong` because it cites sources for an unanswerable question.
