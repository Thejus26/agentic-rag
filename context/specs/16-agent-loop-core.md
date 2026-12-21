# 16. Agent Loop Core and Dispatch

- **Roadmap source**: `spec-roadmap.md`, Sprint 4 > Task 4.2 (subtasks 4.2.1 to 4.2.4)
- **Branch**: `feature/agent-loop-core`
- **Estimate**: 6.5 h
- **Status**: Not started

## 1. Overview

The `Agent` class in `agent.py`: it keeps the message history, calls the LLM, executes the tool requests in each reply through the registry, appends the results, and repeats until the model gives a final answer. It contains no retrieval logic. Whether to search, with what words and how many times is entirely the model's decision; the loop only carries out what the model asks for.

Business value: this is the loop that makes the retrieval agentic. A question like "What did we budget for Q2?" becomes zero, one or several `search_documents` calls, chosen by the model, with a history that is always valid for the provider.

Relation to the roadmap: second task of Sprint 4. Specs 17 to 20 extend it; spec 22 (CLI) drives it. Merge specs 16 to 19 in the same release, since until then a `ToolError` would crash the loop.

## 2. Goals and Non-Goals

**Goals**
- A correct, readable loop with a valid history at every step.
- Handle one or several tool requests per reply and several turns in a row.
- Start each question with fresh per-question tool state (search budget, citation log).

**Non-goals**
- Catching tool failures and the step limit (spec 17), truncating observations (spec 18), logging (spec 19), the citation check (spec 20).
- The system prompt text (spec 21).
- Streaming, memory beyond the in-process history, multiple agents.

## 3. Functional Requirements

1. `Agent.__init__(self, llm: LLMClient, registry: ToolRegistry, *, system_prompt: str, max_iterations: int, max_observation_chars: int)`. `agent.py` imports the `LLMClient` protocol, `models`, `tools.registry`, `config` and `errors`; it does not import `cli`, `ingest`, `embeddings`, `store` or any individual tool module (spec 20 adds one import, `retrieval.citations`).
2. `max_iterations` and `max_observation_chars` must be at least 1, otherwise `ValueError`. `system_prompt` must not be empty.
3. `history` is a read-only property returning a `tuple[Message, ...]`. `reset()` clears it.
4. `run(user_input: str) -> str` raises `ValueError` if `user_input` is empty or whitespace only. Otherwise it calls `registry.begin_question()` (spec 11), so the search budget and citation log start fresh for this question, and appends `Message.user(user_input)`.
5. The loop is a bounded `for` over at most `max_iterations` iterations. One iteration is exactly one call to `llm.send(history, registry.schemas(), system_prompt)`. The behavior when the bound is reached is specified in spec 17.
6. When the reply has no tool requests, the loop appends `Message.assistant(response.text)` and returns `response.text`. This is the path for a question the model answers without searching.
7. When the reply has tool requests, the loop first appends `Message.assistant(response.text, response.tool_requests)`, then executes each request in the order given, appending `Message.tool(ToolResult(...))` after each, before the next model call.
8. A tool result's `tool_call_id` equals the request's `id`. `content` is the string returned by `registry.execute(name, arguments)`.
9. Requests in one reply are executed one after another, never in parallel.
10. Every request gets exactly one result, even if an earlier request in the same reply failed (the failure handling is spec 17; until it exists, an exception propagates and the test for it is added there).
11. If `llm.send` raises an `LLMError`, the history is restored to its state before `run` was called, so a retry starts clean.
12. The loop contains no retrieval decision: it never calls a tool the model did not request, never adds, drops or reorders model requests, and never inspects a query or an observation to decide what to do next. (This is proved in spec 20.)
13. `assert_history_valid(agent.history)` passes after every scenario.
14. `tests/test_agent_core.py` and `tests/test_agent_dispatch.py` use `FakeLLM` and a small test registry (an echo tool with a reset callback) and cover: a direct answer with no tool; one tool call then an answer; two tool calls in one reply; tool calls over three consecutive replies; the exact messages sent to the LLM on each call (history grows as expected); the system prompt and schemas passed each time; `reset()`; empty and whitespace input; constructor validation; an `LLMError` leaving the history as before `run`; `begin_question()` called once at the start of every `run` and not for rejected input; and, with the real default registry (spec 14), `FakeEmbedder` and an in-memory index built from the `corpus` fixture, a run of search, then search, then final answer with `assert_history_valid` passing.

## 4. Non-Functional Requirements

- **Boundedness**: no code path calls the LLM more than `max_iterations` times per `run`.
- **Immutability**: callers can never change the agent's history through the returned tuple.
- **Performance**: loop overhead (excluding the LLM and tools) is under 5 ms per iteration.
- **Typing**: `mypy --strict` passes.
- **Isolation**: the agent knows nothing about documents, embeddings or the index; it works with any registry.

## 5. User Stories

**US-1: Direct answer, no search**
- Given a model that answers without tools
- When the user asks "What can you do?"
- Then `run` returns the text, no embedding or store call happens, and the history holds the user and assistant messages.

**US-2: Two searches, then an answer**
- Given a model that searches, searches again with other words, then answers
- When `run` executes
- Then both searches run in order, each with a matching result in the history, and the final text is returned.

**US-3: Several requests in one turn**
- Given a reply asking for two `search_documents` calls
- When the loop dispatches them
- Then two tool messages follow the assistant message, in the same order.

**US-4: Fresh question**
- Given a question that used up the search budget
- When the user asks the next question
- Then the budget starts again at zero.

## 6. Dependencies

- Specs 02, 03, 11 (registry, `begin_question`), 14 (the default registry, for the real-tools test), 15 (the protocol; `FakeLLM` is enough for tests).
- Libraries: standard library.

## 7. Data Model and Key Entities

`Agent` state: `_history: list[Message]` (private) and configuration values. Constants: none (limits come from `Settings`).

## 8. Interface Contracts

```python
class Agent:
    def __init__(self, llm: LLMClient, registry: ToolRegistry, *, system_prompt: str,
                 max_iterations: int, max_observation_chars: int) -> None: ...
    @property
    def history(self) -> tuple[Message, ...]: ...
    def reset(self) -> None: ...
    def run(self, user_input: str) -> str: ...
```

## 9. Edge Cases and Error Handling

- **A reply with both text and tool requests**: the text is kept in the assistant message; the loop continues.
- **A reply with tool requests but empty text**: allowed.
- **The same search requested twice in a row**: executed both times (a repeat-call guard is not in the sources; the search budget bounds it, spec 13).
- **`run` called again after a final answer**: the history continues (a conversation) and the per-question state resets; use `reset()` to forget the conversation.
- **A tool name containing odd characters**: passed to the registry unchanged; the registry bounds its error text.
- **Keyboard interrupt during `run`**: not caught here; the history may end after an assistant message with unanswered requests. The CLI discards the agent state after an interrupt (spec 22).
- **A long conversation**: the history grows without bound across `run` calls; trimming it is out of scope, and the CLI can `reset()` (accepted for a learning project).

## 10. Open Questions and Assumptions

- **Assumption**: until spec 17 lands, a `ToolError` from the registry propagates out of `run`.
- **Assumption (inferred)**: `begin_question()` at the start of every `run` is how "the count resets for each new question" (roadmap subtask 3.3.2) is realised; see spec 11.
- **Open**: whether to guard against repeating the same failing call. The sources do not ask for it; spec 27 reviews real runs for the need.
- **Assumption**: the system prompt text lives in `agent.py` (spec 21) and is passed in by the caller, so tests can use a short prompt.

## 11. Milestones

1. **M1** (1.5 h): constructor, history, `reset`, `begin_question`, the no-tool path (4.2.1).
2. **M2** (2 h): the dispatch cycle with ordered, matching results (4.2.2).
3. **M3** (1.5 h): several requests per reply, consecutive turns, rollback on `LLMError` (4.2.3).
4. **M4** (1.5 h): `tests/test_agent_core.py` and `tests/test_agent_dispatch.py`, including the search, search, answer run (4.2.4).
