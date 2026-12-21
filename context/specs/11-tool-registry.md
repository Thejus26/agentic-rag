# 11. Tool Registry

- **Roadmap source**: `spec-roadmap.md`, Sprint 3 > Task 3.1 (subtasks 3.1.1 to 3.1.4)
- **Branch**: `feature/tool-registry`
- **Estimate**: 6.5 h
- **Status**: Not started

## 1. Overview

The registry holds each tool's JSON schema and function, validates the model's arguments against the schema, runs the tool, and converts every failure into a typed `ToolError`. It is the boundary where untrusted model output (tool name and arguments) is checked before any tool code runs.

Business value: tools stay small because argument checking, unknown-tool handling and error wrapping live in one place, and the agent loop can treat every failure uniformly. It is also where retrieval failures (a missing index, an embedding outage) become ordinary error observations instead of crashing the run.

Relation to the roadmap: first task of Sprint 3. Spec 13 registers `search_documents` here, spec 14 wires it, and the agent loop (Sprint 4) calls `execute` and `begin_question`.

## 2. Goals and Non-Goals

**Goals**
- Register tools by name with a schema and a function; reject duplicates.
- Validate arguments against the schema before execution, without echoing argument values.
- Wrap all failures as `ToolError` subclasses with the cause chained, including `RetrievalIndexError` and `EmbeddingError`.
- Let a tool register a per-question reset, so state such as the search budget starts fresh for each question.

**Non-goals**
- The tools' own logic (spec 13).
- Turning errors into `Error: ...` observations (the agent loop does that at its boundary).
- Parallel tool execution.

## 3. Functional Requirements

1. `src/agentic_rag/tools/registry.py` defines `ToolFunction = Callable[[dict[str, Any]], str]` and `class ToolRegistry`.
2. `register(schema: ToolSchema, function: ToolFunction, *, reset: Callable[[], None] | None = None) -> None` stores the tool. A second registration with the same `schema.name` raises `ValueError`. A schema whose `parameters` is not a valid JSON schema (checked with `Draft202012Validator.check_schema`) or is not of `"type": "object"` raises `ValueError`. A validator is compiled once at registration.
3. `schemas() -> tuple[ToolSchema, ...]` and `names() -> tuple[str, ...]` return values in registration order.
4. `begin_question() -> None` calls every registered `reset` callback once, in registration order. With no callbacks it does nothing. Exceptions from a callback are not caught (they are programming errors). The agent loop calls it at the start of each `Agent.run`, so per-question state is cleared (inferred; see section 10).
5. `execute(name: str, arguments: object) -> str` runs one tool and returns its observation text.
6. If `name` is not a registered string, `execute` raises `UnknownToolError`. The message is `unknown tool '<name>'` with `<name>` passed through `safe_log_text(name, 64)` (spec 04); when `name` is not a string the message is the fixed text `unknown tool`.
7. If `arguments` is not a `dict`, `execute` raises `InvalidArgumentsError("arguments must be a JSON object")`. A `str` (provider arguments that were not a JSON object, spec 03) falls under this rule.
8. Arguments are validated against `schema.parameters` with `jsonschema` (chosen in M2). A failure raises `InvalidArgumentsError` naming the tool, the argument and the violated rule, for example `invalid arguments for 'search_documents': 'query' is a required property` or `... 'top_k' violates 'maximum'`. The message is built from the failing keyword and the schema's property names. It never contains an argument value, and the names of unexpected keys the model sent are not echoed (`... unexpected argument`). When several rules fail, the one with the alphabetically first argument path is reported, so the message is deterministic.
9. A `ToolError` raised by the tool function is re-raised unchanged.
10. `RetrievalIndexError` raised by a tool becomes `ToolExecutionError(INDEX_UNAVAILABLE_MESSAGE)` and `EmbeddingError` becomes `ToolExecutionError(EMBEDDING_UNAVAILABLE_MESSAGE)`, both with `raise ... from exc`. The constants are module-level in `registry.py`: `"the document index is not available"` and `"the search service is not available"`. Neither contains exception text, a path, a provider message or a model name. This is the backstop; spec 13 maps the same errors itself with the same constants.
11. Any other `Exception` raised by the tool function is wrapped as `ToolExecutionError(f"tool '{name}' failed ({type(exc).__name__})")` with `raise ... from exc`. The original exception text is not included, because it may contain host paths. `BaseException` (such as `KeyboardInterrupt`) is not caught.
12. A tool that returns a non-string raises `ToolExecutionError("tool '<name>' returned a non-text result")`.
13. The function receives a shallow copy of the arguments, so a tool cannot change the caller's dictionary.
14. The registry logs one `DEBUG` line per execution with the sanitized tool name, outcome class and duration. It never logs arguments.
15. The registry never calls `eval`, `exec` or any dynamic import on the tool name or arguments.
16. `tests/test_registry.py` covers: a normal call; a duplicate name; an invalid schema; a non-object schema; an unknown tool; a tool name with control characters and one over 64 characters; a non-string tool name; non-object arguments (list, string, `None`); a missing required field; a wrong type; an extra property (the schema sets `additionalProperties: false`); a value above `maximum` and a string above `maxLength`; a `ToolError` passing through unchanged; an `OSError` and a `KeyError` wrapped with the cause chained; `RetrievalIndexError` and `EmbeddingError` mapped to the fixed wording; a non-text result; `begin_question` calling the callbacks in order and doing nothing when none exist; the copy of the arguments; and that no message contains an argument value or exception text.

## 4. Non-Functional Requirements

- **Security**: error messages never echo argument values, unknown key names or exception text; the tool name in a message is bounded in length and sanitized.
- **Performance**: validation plus dispatch overhead is under 2 ms per call for arguments under 1 KB.
- **Typing**: `mypy --strict` passes (`types-jsonschema` in `requirements-dev.txt`).
- **Isolation**: the registry imports only `models`, `errors`, `logtext`, `jsonschema` and the standard library.

## 5. User Stories

**US-1: Unknown tool**
- Given a registry holding `search_documents`
- When the model requests `delete_file`
- Then `UnknownToolError("unknown tool 'delete_file'")` is raised and nothing runs.

**US-2: Bad arguments**
- Given `search_documents` requires `query`
- When the model sends `{}`
- Then `InvalidArgumentsError` names the missing `query` and the tool does not run.

**US-3: Index problem becomes an observation**
- Given a tool that raises `RetrievalIndexError`
- When `execute` runs it
- Then a `ToolExecutionError` with the fixed wording is raised, the original error is its `__cause__`, and the loop can return it to the model.

**US-4: New question, fresh state**
- Given a tool registered with a reset callback
- When `begin_question()` is called
- Then the callback runs once.

## 6. Dependencies

- Specs 02 (errors), 03 (`ToolSchema`) and 04 (`safe_log_text`).
- Library: **`jsonschema`** (assumed choice, see section 10), pinned in `requirements.txt`, with `types-jsonschema` in `requirements-dev.txt`. This is the first runtime package after `python-dotenv` (spec 01) and the retrieval packages (spec 05).

## 7. Data Model and Key Entities

`ToolRegistry` holds an ordered mapping `name -> (ToolSchema, ToolFunction, compiled validator)` and an ordered list of reset callbacks. Constants: `INDEX_UNAVAILABLE_MESSAGE`, `EMBEDDING_UNAVAILABLE_MESSAGE`, `MAX_TOOL_NAME_LOG_CHARS = 64`.

## 8. Interface Contracts

```python
ToolFunction = Callable[[dict[str, Any]], str]

class ToolRegistry:
    def register(self, schema: ToolSchema, function: ToolFunction, *,
                 reset: Callable[[], None] | None = None) -> None: ...
    def schemas(self) -> tuple[ToolSchema, ...]: ...
    def names(self) -> tuple[str, ...]: ...
    def begin_question(self) -> None: ...
    def execute(self, name: str, arguments: object) -> str: ...
```

Raises: `ValueError` (registration misuse, a programming error), `UnknownToolError`, `InvalidArgumentsError`, `ToolExecutionError`, and any `ToolError` raised by a tool.

## 9. Edge Cases and Error Handling

- **Extra keys** when the schema forbids them: `InvalidArgumentsError` without naming the keys.
- **Right type but empty** (`{"query": ""}`): rejected by the tool schema's `minLength`; a whitespace-only value passes the schema and is handled by the tool (spec 13).
- **A tool function that raises a `ToolError` subclass of its own**: passed through, so spec 13 can choose fixed wording.
- **Very large argument values**: no limit here; the tool schema bounds them with `maxLength`, and the LLM client caps the response size (spec 15).
- **Nested objects in arguments**: validated by the schema; the registry does not walk them itself.
- **A reset callback that raises**: propagates out of `begin_question`; the loop treats it as a bug, not as a tool failure.

## 10. Open Questions and Assumptions

- **Assumption**: `jsonschema` is used rather than `pydantic`, because tool schemas are already JSON schemas that go to the model, and the standards name `jsonschema.Draft202012Validator`. The roadmap leaves this open (subtask 3.1.2); the choice is recorded as a comment in `requirements.txt` and in `project-overview.md` (Stack).
- **Assumption (inferred)**: the `reset` callback and `begin_question()` are added so the search budget (spec 13) and the citation log (spec 12) reset for each question without the agent importing them. The roadmap says the count is "reset by `Agent.run`" (subtask 3.3.2) but names no mechanism. The agent loop spec must call `registry.begin_question()` at the start of `run`.
- **Assumption**: the fixed wording of `INDEX_UNAVAILABLE_MESSAGE` and `EMBEDDING_UNAVAILABLE_MESSAGE` is chosen here; the roadmap only requires "fixed wording, no absolute path or provider text".
- **Open**: whether to cap argument string length globally. This spec leaves it to each tool's schema.

## 11. Milestones

1. **M1** (1.5 h): `ToolFunction`, `ToolRegistry`, registration rules, `schemas`, `names`, the reset hook (3.1.1).
2. **M2** (2 h): choose and install `jsonschema`, record the decision, argument validation with value-free messages (3.1.2).
3. **M3** (2 h): `execute` with the full error mapping and chained causes (3.1.3).
4. **M4** (1 h): `tests/test_registry.py` (3.1.4).
