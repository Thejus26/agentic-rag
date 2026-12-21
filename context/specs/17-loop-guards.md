# 17. Loop Guards and Error Handling

- **Roadmap source**: `spec-roadmap.md`, Sprint 4 > Task 4.3 (subtasks 4.3.1 to 4.3.4)
- **Branch**: `feature/loop-guards`
- **Estimate**: 4.5 h
- **Status**: Not started

## 1. Overview

Makes the loop safe to run: it always ends, and tool failures become observations the model can react to instead of crashes. Covers the step limit and the error boundary where tools are dispatched, including index and embedding problems during a search.

Business value: a missing index, an embedding outage or a malformed tool call must not crash the assistant. They are information for the model, which can tell the user the documents are unavailable. The step limit stops a model that keeps rewriting queries from looping forever.

Relation to the roadmap: Task 4.3, extending spec 16. Merge specs 16 to 19 together.

## 2. Goals and Non-Goals

**Goals**
- Raise `MaxIterationsError` when the step limit is reached, with a valid history.
- Catch `ToolError`, `RetrievalIndexError` and search-time `EmbeddingError` at the dispatch boundary and return their text as the tool result.
- Let API and configuration errors propagate unchanged.

**Non-goals**
- Truncating observations (spec 18), logging (spec 19).
- Retrying failed calls automatically.
- A repeat-call guard (not in the sources).
- The search limit itself: that is a normal observation from the tool (spec 13), not a loop guard.

## 3. Functional Requirements

**Step limit (subtask 4.3.1)**
1. If `max_iterations` model calls have happened in one `run` and the last reply still contains tool requests, the loop first executes and answers those requests (so the history stays valid) and then raises `MaxIterationsError(iterations=max_iterations)`.
2. After `MaxIterationsError` the history is not rolled back; it ends with tool results and is valid for a later `run`.

**Error boundary (subtask 4.3.2)**
3. Inside the dispatch step, a `ToolError` (any subclass: `UnknownToolError`, `InvalidArgumentsError`, `ToolExecutionError`) is caught. The tool result is `ToolResult(tool_call_id=id, content=f"Error: {exc}", is_error=True)`.
4. `RetrievalIndexError` and `EmbeddingError` are caught at the same point and handled the same way, with `Error: <message>`. The registry normally converts them to `ToolExecutionError` first (spec 11), so this is a second line of defense for a registry that lets them through.
5. Messages come from specs 08, 09, 11 and 13 and contain only fixed wording and corpus-relative names; the agent adds no absolute path, provider text or exception detail.
6. A failed call counts as an ordinary step toward the limit, and the loop never retries it on its own.
7. A request that fails does not prevent the remaining requests in the same reply from running.
8. A search that finds nothing or reaches the search limit is not an error: it arrives as a normal tool result (`is_error=False`), and the loop treats it like any other.

**Propagation (subtask 4.3.3)**
9. `LLMError`, `ConfigError`, `MaxIterationsError` and `KeyboardInterrupt` are not caught by the dispatch boundary and propagate unchanged.
10. The agent does not catch bare `Exception`. The registry already wraps unexpected tool exceptions (spec 11), and an `IngestError` can never occur inside a tool call.

**Tests (subtask 4.3.4)**
11. `tests/test_agent_guards.py` covers the loop scenarios 7 to 11 of `coding-standards.md` section 9: a model that never gives a final answer hits the limit and raises `MaxIterationsError` with the right count, with a valid history; a tool raising an exception (for example a `RetrievalIndexError` from a store stub) becoming an observation that the next model call sees; an `EmbeddingError` during a search doing the same; a registry that lets `RetrievalIndexError` and `EmbeddingError` through directly, still handled; an unknown tool name; malformed arguments (a string, a missing `query`, a `top_k` over the cap) each becoming an observation; a model that recovers after an error by sending a corrected call; one failing and one succeeding request in the same reply; the search limit message and a no-hit result continuing the loop as normal observations; `APIError`, `RateLimitError` and `LLMTimeoutError` propagating with the history restored; `ConfigError` propagating; a failed call consuming an iteration; and `max_iterations=1` with a first reply that asks for a tool, which executes it and then raises. No observation produced by these tests contains an absolute path.

## 4. Non-Functional Requirements

- **Boundedness**: at most `max_iterations` LLM calls per `run`; at most `max_iterations * (requests per reply)` tool executions.
- **Safety**: no absolute host path appears in any observation produced by the agent's own code.
- **Typing**: `mypy --strict` passes.

## 5. User Stories

**US-1: Step limit**
- Given a model that keeps rewriting its query and searching
- When `run` reaches `max_iterations`
- Then `MaxIterationsError` is raised and the history contains a result for every request.

**US-2: Missing index is information, not a crash**
- Given an index that cannot be opened
- When the model searches
- Then it receives `Error: the document index is not available` as the tool result and the loop continues, so the model can tell the user.

**US-3: API failure is not hidden**
- Given the provider times out on every retry
- When `run` calls the client
- Then `LLMTimeoutError` reaches the caller and the history is restored.

## 6. Dependencies

- Specs 02, 03, 08, 09 (the error types and their wording), 11, 13, 16.
- Libraries: standard library.

## 7. Data Model and Key Entities

`ToolResult.is_error` marks error observations (used by logging and by the transcript review).

## 8. Interface Contracts

Behavior of `Agent.run` extends spec 16:
- Returns `str` on a final answer.
- Raises `MaxIterationsError` at the limit; `LLMError` and `ConfigError` from below.
- Never raises `ToolError`, `RetrievalIndexError` or `EmbeddingError`.

## 9. Edge Cases and Error Handling

- **`max_iterations=1`** with a model that answers immediately: fine. With a tool request in the first reply: the request is executed, then `MaxIterationsError`.
- **A tool result that is an empty string**: stored as is (tools return explicit messages for empty cases, so this indicates a bug).
- **A search-time error while the model asked for several searches**: only the failing request becomes an error result.
- **A very long error message**: truncated by spec 18.
- **The model ignores an error and answers from memory**: allowed by the loop; the system prompt (spec 21) tells it not to present such an answer as sourced, and the transcript review (spec 27) checks it.
- **`MAX_SEARCHES` at or above `max_iterations`**: the search limit could never take effect before the step limit; spec 20 tests that the defaults keep it below.

## 10. Open Questions and Assumptions

- **Assumption**: the roadmap asks for the limit to raise after "reaching" it; this spec answers all pending requests first to keep the history valid, which the roadmap does not state.
- **Assumption**: errors from the embedder and store are shown to the model with their fixed wording (`Error: <message>`) because those messages were written to be free of paths and provider text (specs 08 and 09).
- **Open**: whether the observation should be prefixed `Error:` only when `is_error` is set (as here) or never; the model sees the same text either way.

## 11. Milestones

1. **M1** (1 h): iteration counter and `MaxIterationsError` (4.3.1).
2. **M2** (1.5 h): error boundary for `ToolError`, `RetrievalIndexError` and `EmbeddingError` (4.3.2).
3. **M3** (0.5 h): propagation rules for `LLMError` and `ConfigError` (4.3.3).
4. **M4** (1.5 h): `tests/test_agent_guards.py` (4.3.4).
