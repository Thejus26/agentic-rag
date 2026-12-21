# 19. Structured Logging

- **Roadmap source**: `spec-roadmap.md`, Sprint 4 > Task 4.5 (subtasks 4.5.1 to 4.5.2)
- **Branch**: `feature/structured-logging`
- **Estimate**: 3 h
- **Status**: Not started

## 1. Overview

Adds the log lines that make the agent's behavior visible: one line per loop step and per tool call, with latency and outcome, and a dedicated line for each search showing the query the model chose and how many passages it found. Logs never contain document text, keys or absolute host paths. This spec also fixes the grammar of every log line the agent side emits, so tests and transcript reviews can rely on it.

Business value: in an agentic retrieval system the interesting behavior is the model's choices: whether it searched, how it reworded a weak query, when it gave up. The log shows exactly that, and it is safe to share in a bug report because it holds no document content.

Relation to the roadmap: fifth task of Sprint 4. Used by the live runs and transcript review (spec 27) and the comparison (spec 26).

## 2. Goals and Non-Goals

**Goals**
- Consistent, parseable, single-line log messages.
- Levels that separate normal operation from failures, empty searches and a spent budget.
- Proof (tests) that sensitive data never appears.

**Non-goals**
- Configuring handlers or formats (only `cli.py` does that, spec 22).
- Saving transcripts or traces to files.
- Ingestion log lines (specs 06 and 10) and embedding or LLM retry lines (specs 08 and 15), which follow the same rules.

## 3. Functional Requirements

1. `agent.py`, `tools/` modules and `retrieval/` modules create loggers with `logging.getLogger(__name__)` and never call `basicConfig`, add handlers or set levels.
2. After each LLM reply, the agent logs at `INFO`: `step=<n> requested_tools=<comma-separated names or none>`.
3. After each tool execution, the agent logs at `INFO` for success: `tool_call name=<name> args=<summary> duration_ms=<int> ok=true result_chars=<int>`.
4. For a failed tool call (unknown tool, invalid arguments, execution failure, index or embedding problem) the same line is logged at `WARNING` with `ok=false error_type=<exception class name>`.
5. `<summary>` for arguments lists each key with its value when the value is a string, formatted `key='value'`, each value passed through `safe_log_text(value, 60)`. Non-string values are shown as their type name (`top_k=int`). The summary is cut to 160 characters. When arguments are not a dict the summary is `args=<invalid>`.
6. The `search_documents` handler (spec 13) logs one line per call on its own logger: `search n=<k>/<limit> query='<sanitized query>' hits=<int> duration_ms=<int> outcome=<hits|no_hits|limit|error>`. The level is `INFO` for `hits` and `WARNING` for `no_hits`, `limit` and `error`, so an empty search and a spent budget are easy to find. The query is the cleaned search text passed through `safe_log_text(query, 80)`. Passage text, scores and chunk text are never logged.
7. When an observation is truncated (spec 18), the agent logs at `WARNING`: `observation_truncated name=<name> removed_chars=<int>`.
8. When an `LLMError` occurs, the agent logs at `ERROR`: `llm_error type=<class name>` and re-raises. It does not log the exception message or any request data.
9. `MaxIterationsError` is logged at `WARNING` as `max_iterations_reached iterations=<n>` before it is raised.
10. Spec 20 adds two `WARNING` lines in the same style: `citation_not_retrieved source='<sanitized name>'` and `answer_without_citation`. Their format is fixed here.
11. Nothing in `agent.py`, `registry.py`, the tool or the retrieval modules logs observation text, passage text, history messages, the system prompt, API keys, headers, the corpus or index path, or any absolute path.
12. Durations are measured with `time.perf_counter`.
13. `tests/test_logging.py` uses `caplog`, the `corpus` fixture and the real default registry with `FakeEmbedder` and `FakeLLM`, and asserts: the expected lines and levels for a successful run (a `step` line per reply, a `search` line at `INFO` with `hits`, and a `tool_call` line); a `search` warning with `no_hits` for a query that matches nothing (store stub); a `search` warning with `limit` when the budget is spent; a `tool_call` warning for an unknown tool and one for an index problem; a truncation warning; an `ERROR` for an LLM failure; `max_iterations_reached`; that the rewritten query of a second search is logged as the model wrote it (sanitized); and that no record contains the fake API key `test-key`, the text of any sample document or its chunks, `TOP SECRET`, the absolute path of `tmp_path`, or a newline inside a message. A query and a document name containing a newline are each logged on one line.

## 4. Non-Functional Requirements

- **Privacy**: logs may be shared in a bug report; they must be safe to share.
- **Overhead**: logging adds under 1 ms per tool call at `INFO`.
- **Format stability**: field names (`step`, `tool_call`, `search`, `name`, `args`, `query`, `hits`, `n`, `duration_ms`, `ok`, `result_chars`, `error_type`, `outcome`, `observation_truncated`, `removed_chars`, `llm_error`, `max_iterations_reached`, `citation_not_retrieved`, `answer_without_citation`) are fixed so transcripts and tests can rely on them.

## 5. User Stories

**US-1: Follow a run**
- Given a question the model answers after two searches, with `-v` enabled
- When the developer reads stderr
- Then there is one `step` line per model reply, one `search` line per search showing each query, and one `tool_call` line per tool call.

**US-2: See a rewrite**
- Given a first search that finds nothing and a reworded second search
- When the log is read
- Then it shows the first query with `outcome=no_hits` at `WARNING` and the second query with `outcome=hits`.

**US-3: Safe to share**
- Given any run over the sample corpus
- When the log is searched for passage text, the API key or the absolute path of the corpus
- Then none is found.

## 6. Dependencies

- Specs 04 (`safe_log_text`), 11 (registry log line), 13 (the search line), 16, 17, 18.
- Libraries: standard library (`logging`, `time`).

## 7. Data Model and Key Entities

No entities. Logger names: `agentic_rag.agent`, `agentic_rag.tools.registry`, `agentic_rag.tools.search_documents`, `agentic_rag.retrieval.search`, `agentic_rag.llm`, `agentic_rag.embeddings`, `agentic_rag.store`.

## 8. Interface Contracts

Log line grammar (space-separated `key=value`; values containing spaces are single-quoted):

```
INFO    step=1 requested_tools=search_documents
INFO    search n=1/4 query='Q2 budget' hits=3 duration_ms=12 outcome=hits
INFO    tool_call name=search_documents args=query='Q2 budget' duration_ms=14 ok=true result_chars=2210
INFO    step=2 requested_tools=none
WARNING search n=2/4 query='holiday carryover rules' hits=0 duration_ms=9 outcome=no_hits
WARNING tool_call name=nothing args=<invalid> duration_ms=0 ok=false error_type=UnknownToolError
```

## 9. Edge Cases and Error Handling

- **A model-supplied query with quotes or control characters**: sanitized by `safe_log_text`; quotes are kept as is.
- **A tool name that is very long or unknown**: sanitized and cut like arguments.
- **Logging inside a `finally` block** must not mask the original exception.
- **When logging is disabled**: the code still works (no side effects on behavior).
- **Two lines per search call** (the `search` line and the `tool_call` line) are intended: the first carries retrieval facts, the second is the generic dispatch record.
- **A document name in a citation warning** is passed through `safe_log_text` before logging.

## 10. Open Questions and Assumptions

- **Assumption**: logging the model-written query is acceptable because it is the model's text, not document content, and it is needed to review query rewriting. It is sanitized and cut at 80 characters.
- **Assumption (inferred)**: the `search` line and its levels are defined here rather than in spec 13, so the grammar sits in one place; spec 13's logging requirement refers to this spec.
- **Open**: whether log lines should be JSON for easier parsing. The sources say only "log one line per step" and use the `logging` module.

## 11. Milestones

1. **M1** (1.5 h): log calls in the agent, the registry and the search handler, with the argument summary (4.5.1).
2. **M2** (1.5 h): `tests/test_logging.py` including the no-leak assertions (4.5.2).
