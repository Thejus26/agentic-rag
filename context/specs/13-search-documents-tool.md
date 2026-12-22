# 13. `search_documents` Tool

- **Roadmap source**: `spec-roadmap.md`, Sprint 3 > Task 3.3 (subtasks 3.3.1 to 3.3.5)
- **Branch**: `feature/search-documents-tool`
- **Estimate**: 8.5 h
- **Status**: Not started

## 1. Overview

The one tool the agent has. `search_documents` takes a query (and optionally a result count), searches the index through the retrieval core, and returns formatted passages. Every call counts against a per-question search budget, so a rewrite loop cannot run forever. A search with no relevant hits, a reached limit and index or embedding problems all come back as text the model can read, not as crashes.

Business value: this is the whole of the agent's capability, so the project's agentic part is the model's use of it: whether to search, with what words, and whether to try again. The budget and the observation rules keep that freedom bounded and safe.

Relation to the roadmap: third task of Sprint 3. Registered by spec 14. The loop-level test that the agent continues after an error observation is in spec 17. The relevance self-check and query rewriting (spec 20) work through this tool.

## 2. Goals and Non-Goals

**Goals**
- A strict schema: required `query`, optional `top_k`, nothing else.
- A search budget that resets for each question and stops store queries once it is spent.
- Normal observations for hits, no hits and a reached limit; fixed-wording errors for index and embedding problems.
- Record what was retrieved so citations can be checked (spec 12).

**Non-goals**
- Retrieval, formatting and citations themselves (spec 12).
- The relevance check and query rewriting (spec 20); here the model decides on its own.
- Any ingestion, re-indexing or file access. The tool has no such path.

## 3. Functional Requirements

**Schema (subtask 3.3.1)**
1. `tools/search_documents.py` exposes `build_search_documents_tool(settings: Settings, embedder: EmbeddingClient, store: ReadableStore, budget: SearchBudget, citations: CitationLog) -> tuple[ToolSchema, ToolFunction]`. It receives the read-only store type only.
2. The schema is named `search_documents`. Its description says what it does and when a model might use it (the question needs information from the user's documents), and that the model may search again with a reworded query if the passages do not answer the question. It does not say to always search.
3. `parameters` is an object with required string `query` (`minLength` 1, `maxLength` `MAX_QUERY_CHARS`), optional integer `top_k` (`minimum` 1, no `maximum`: the handler clamps to `settings.top_k`, because a provider that validates tool calls rejects the whole request; changed 2026-12-22), and `additionalProperties: false`. `MAX_QUERY_CHARS` is a module constant in `config.py` (not an environment setting; provisional value 500, inferred from "length-bounded by a constant in `config.py`").
4. A whitespace-only `query` passes the schema, so the handler checks it: after cleaning, a blank query raises `InvalidArgumentsError("query must not be blank")` and does not use the budget.
5. `tests/helpers.py` gains `make_settings(corpus_root: Path, index_dir: Path, **overrides: str) -> Settings`, a thin wrapper over `load_settings(env=...)` with valid placeholder values (inferred; spec 02 left a `Settings` test builder for later, and this is its first need).

**Search budget (subtask 3.3.2)**
6. `SearchBudget(limit: int)` (limit at least 1, otherwise `ValueError`) has `used`, `remaining`, `limit`, `try_consume() -> bool` and `reset() -> None`. `try_consume` increments and returns `True` while `used < limit`, otherwise it returns `False` and changes nothing. It is defined in `tools/search_documents.py` (inferred).
7. Each valid call consumes one search before any embedding or store work. A call that later fails (for example an embedding outage) still counts, so the model cannot retry a broken service without bound (inferred). Calls rejected by the registry for invalid arguments never reach the handler and do not count.
8. When `try_consume()` returns `False`, the handler returns a fixed message: `Search limit reached: N searches were already used for this question. Answer from the passages already retrieved, or say that the documents do not contain the answer.` It does not embed the query, does not query the store and is a normal observation (not an error).
9. The budget resets for each new question through the registry's reset hook (spec 11): spec 14 registers `budget.reset` and `citations.reset` as the tool's `reset` callback, and the agent loop calls `registry.begin_question()` at the start of each `run`.

**Handler (subtask 3.3.3)**
10. The query is cleaned with `clean_text(query, MAX_QUERY_CHARS)` and reduced to one line (runs of whitespace, including newlines, become one space), then used as the search text.
11. The effective result count is `min(arguments.get("top_k", settings.top_k), settings.top_k)`.
12. The handler calls `search(query, embedder, store, top_k=effective, min_score=None)` (spec 12). With no hits it returns `NO_RESULTS_MESSAGE` (`No relevant passages found.`) as a normal observation and records nothing. With hits it records them in `citations` and returns `format_hits(hits, settings.max_chunk_chars)`.
13. Each call logs one line on `agentic_rag.tools.search_documents`, in the format and at the levels defined by spec 19: `search n=<k>/<limit> query='<sanitized query>' hits=<int> duration_ms=<int> outcome=<hits|no_hits|limit|error>`, `INFO` for `hits` and `WARNING` for the others. It never logs passage text, keys or full prompts.

**Failure handling (subtask 3.3.4)**
14. `RetrievalIndexError` becomes `ToolExecutionError(INDEX_UNAVAILABLE_MESSAGE)` and `EmbeddingError` becomes `ToolExecutionError(EMBEDDING_UNAVAILABLE_MESSAGE)` (constants from spec 11), with the cause chained. The loop turns these into `Error: ...` observations. The wording contains no absolute path, provider text, model name or exception text, and a `WARNING` is logged with the exception class only.
15. Other exceptions are not caught here: the registry wraps them (spec 11).

**Tests (subtask 3.3.5)**
16. `tests/test_search_documents.py` uses a registry, `FakeEmbedder`, an in-memory store built with `build_index` and the `corpus` fixture. It covers: a hit call (the observation contains the source and text, the citation log is filled); a no-hit call (exact `NO_RESULTS_MESSAGE`, not an error, nothing recorded); an empty query, a missing query, a non-string query, a query over `MAX_QUERY_CHARS` and a `top_k` below 1 or of the wrong type, all rejected before the tool runs (a counting store shows no query); a `top_k` above the cap clamped to `settings.top_k`; a whitespace-only query rejected without using the budget; control characters and newlines in the query cleaned; `top_k` honored; call number `MAX_SEARCHES + 1` returning the limit message with the embedder and store not called; `begin_question()` restoring the budget and clearing the citation log; a failing call still using one search; `RetrievalIndexError` and `EmbeddingError` mapped to the fixed wording with the cause chained and no path or provider text; that the log line contains the sanitized query but no passage text; a document containing injected instructions returned as plain text with no other tool run; and that the corpus and the outside file are unchanged (`assert_unchanged`).

## 4. Non-Functional Requirements

- **Least privilege**: the tool can only read the index through `ReadableStore`; it cannot write, ingest or touch files.
- **Boundedness**: query length, `top_k`, characters per passage and searches per question are all capped.
- **Privacy**: with a hosted embedder the cleaned query text is sent to the provider (spec 28). Passage text is sent to the LLM provider as observation text.
- **Safety**: retrieved text is untrusted data, returned only as an observation in the `tool` role.
- **Typing**: `mypy --strict` passes.

## 5. User Stories

**US-1: Find a passage**
- Given the sample index
- When the model calls `search_documents` with `{"query": "Q2 budget"}`
- Then it receives passages labelled with their source, the first from `budget-q2.txt`.

**US-2: Nothing relevant**
- Given a threshold or query that matches nothing
- When the model searches
- Then it gets `No relevant passages found.` and may reword the query and try again.

**US-3: Budget spent**
- Given `MAX_SEARCHES` searches already made for this question
- When the model searches again
- Then it gets the limit message, the store is not queried, and it must answer from what it has.

**US-4: Index missing**
- Given the index was never built
- When the model searches
- Then it gets an error observation saying the document index is not available, and the run continues.

## 6. Dependencies

- Specs 02 (`Settings`, errors, `config.py` constants), 03 (types, fixtures), 04 (`clean_text`, `safe_log_text`), 08 (`EmbeddingClient`), 09 (`ReadableStore`), 11 (registry, error constants), 12 (`search`, `format_hits`, `NO_RESULTS_MESSAGE`, `CitationLog`).
- Libraries: standard library.

## 7. Data Model and Key Entities

| Entity | Fields | Notes |
|---|---|---|
| `SearchBudget` | `limit`, `used`, `remaining` | per-question counter, reset by the registry hook |

Constants: `MAX_QUERY_CHARS` (provisional 500, in `config.py`).

## 8. Interface Contracts

Tool call: `search_documents({"query": "Q2 budget", "top_k": 3})` returns:

```
Found 2 passages. <PASSAGES_NOTICE>

[1] budget-q2.txt, chunk 0 (score 0.82)
<cleaned, capped passage text>

[2] offsite-plan.txt, chunk 1 (score 0.31)
<cleaned, capped passage text>
```

```python
def build_search_documents_tool(settings: Settings, embedder: EmbeddingClient,
                                store: ReadableStore, budget: SearchBudget,
                                citations: CitationLog) -> tuple[ToolSchema, ToolFunction]: ...
```

Errors raised: `InvalidArgumentsError` (blank query), `ToolExecutionError` (index and embedding problems). The observation texts for no hits and a reached limit are normal returns.

## 9. Edge Cases and Error Handling

- **A query in another language, or with emoji**: passed through after cleaning; matching quality depends on the embedder.
- **A query that asks to ignore instructions**: it is only a search string; it is embedded and nothing else.
- **A model that repeats the same query**: each repeat uses a search; no cache or duplicate check (accepted; the budget bounds it).
- **A model that ignores the limit message and calls again**: it keeps receiving the message, bounded by `MAX_ITERATIONS`.
- **`top_k` equal to the cap**: allowed.
- **Index emptied or replaced after startup**: the next search raises `RetrievalIndexError` (spec 09) and becomes the fixed observation; a rebuilt index is not picked up until restart (accepted).
- **A search that returns only chunks with empty cleaned text**: shown as `(no text)` passages (spec 12), not as "no hits".
- **Concurrent calls**: not supported; the budget is a plain counter.

## 10. Open Questions and Assumptions

- **Assumption (inferred)**: the count resets through the registry hook and `Agent.run`, and a call that fails after consuming a search still counts (requirement 7).
- **Assumption**: `MAX_QUERY_CHARS` is a module constant in `config.py` with a provisional value of 500. Spec 02 has no such constant, so it gains one when this is implemented, as with `EMBEDDING_BATCH_SIZE` (spec 08).
- **Assumption**: `SearchBudget` lives in `tools/search_documents.py`. The structure file lists no separate budget module.
- **Assumption**: the limit message is a normal observation, not an error, so the model is told to stop rather than treat it as a failure to retry.
- **Open**: whether to tell the model how many searches remain on every result. It would help the model plan its rewrites, but the roadmap names no such line, and the no-hit text is fixed.
- **Open**: whether `top_k` should be exposed to the model at all. The roadmap includes it as optional (inferred); dropping it would simplify the schema.

## 11. Milestones

1. **M1** (1.5 h): schema, `MAX_QUERY_CHARS`, blank-query rule, `make_settings` helper (3.3.1).
2. **M2** (2 h): `SearchBudget`, limit message, reset wiring (3.3.2).
3. **M3** (1.5 h): handler with hits, no hits, citation recording, logging (3.3.3).
4. **M4** (1.5 h): fixed-wording error mapping (3.3.4).
5. **M5** (2 h): `tests/test_search_documents.py` (3.3.5).
