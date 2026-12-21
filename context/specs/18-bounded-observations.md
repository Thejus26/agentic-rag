# 18. Bounded Observations

- **Roadmap source**: `spec-roadmap.md`, Sprint 4 > Task 4.4 (subtasks 4.4.1 to 4.4.2)
- **Branch**: `feature/bounded-observations`
- **Estimate**: 2 h
- **Status**: Not started

## 1. Overview

Truncates every tool observation before it enters the message history, with a visible marker, so a search that returns several large passages can never fill the model's context window. It is the loop's own last line of defense: the retrieval code already caps each passage (spec 12), and this cap bounds the whole observation.

Business value: bounded cost and predictable behavior. The marker also tells the model that it saw only part of the output, so it can say so in its answer or search again with a narrower query.

Relation to the roadmap: Task 4.4, a small extension of the loop from specs 16 and 17. Merge these specs together.

## 2. Goals and Non-Goals

**Goals**
- One truncation point in the agent, applied to every observation.
- A marker that states how much was dropped.
- A warning log when truncation happens.

**Non-goals**
- Per-passage caps and the number of results (spec 12 and spec 13 apply those first).
- Summarizing or compressing text.

## 3. Functional Requirements

1. After the agent obtains an observation (a tool's returned text, or the error text from spec 17), it truncates it to `max_observation_chars` characters.
2. When the text is longer than the limit, the stored text is the first `max_observation_chars` characters followed by `\n... [truncated, N more characters]`, where `N` is the number of characters removed. The wording is identical to the marker in spec 04 (duplicated by design: `agent.py` may not import tool modules, spec 16 requirement 1).
3. Text at or under the limit is stored unchanged, with no marker.
4. The truncated text, not the original, is stored in the history and sent to the model on every later call.
5. Truncation applies to error observations as well as successful ones, and to the "no results" and "limit reached" texts (which are short and are never cut in practice).
6. The truncation function is a private helper `_truncate(text: str, max_chars: int) -> str` in `agent.py`, pure and without side effects.
7. When truncation happens, the caller logs one `WARNING` line `observation_truncated name=<tool> removed_chars=<int>`, in the format defined by spec 19. No observation text is logged.
8. `tests/test_agent_truncation.py` covers: output one character under, exactly at, and one character over the limit; a very large output (1 million characters from an echo tool); the stored history holds the truncated text, not the original; the marker's `N` equals the removed count; an over-long error message truncated; the text sent to `FakeLLM` on the next call being the truncated text; the `WARNING` being logged once with the right count and no observation text; and, with the real default registry and a small `max_observation_chars`, a search result cut with the marker (loop scenario 13 of `coding-standards.md` section 9: oversized chunk text is truncated before it enters the history).

## 4. Non-Functional Requirements

- **Context control**: an observation never exceeds `max_observation_chars` plus the marker (about 40 characters; 8,000 plus the marker at the default).
- **Performance**: truncating 1 million characters takes under 10 ms and does not copy the text more than once.
- **Typing**: `mypy --strict` passes.

## 5. User Stories

**US-1: Huge output**
- Given a tool returns 50,000 characters
- When the agent stores the observation
- Then the history holds the first `max_observation_chars` characters and a marker stating how many were dropped.

**US-2: Honest answers**
- Given a search result that ends with a truncation marker
- When the model answers
- Then it can see that it saw only part of the results and can say so or search with narrower words (the prompt asks it to, spec 21).

## 6. Dependencies

- Specs 02 (`max_observation_chars`), 04 (the marker wording), 16 (the loop), 17 (error text), 19 (the log line format).
- Libraries: standard library.

## 7. Data Model and Key Entities

Constant: the marker template `"\n... [truncated, {n} more characters]"` (a private module constant in `agent.py`).

## 8. Interface Contracts

```python
def _truncate(text: str, max_chars: int) -> str: ...
```

Used inside the dispatch step of `Agent.run`; not part of the public API.

## 9. Edge Cases and Error Handling

- **`max_chars` at least 1**: the constructor validates it (spec 16).
- **Surrogate pairs or combining marks**: counted in Python characters; a cut inside a combining sequence is accepted.
- **An observation that already ends with the retrieval marker**: it is a normal string and is cut again only if it is over the limit.
- **An empty observation**: stored as is.
- **Later passages lost**: if the formatted passages exceed the cap, the last ones are cut. The defaults are checked against the cap by a test in spec 12, and a `WARNING` makes any cut visible.

## 10. Open Questions and Assumptions

- **Open**: whether the marker wording should live in one shared place to remove the duplication with spec 04. If spec 12's blocking decision moves the text helper to `src/agentic_rag/text.py`, the constant could be shared without breaking the rule about tool imports.
- **Assumption**: the default limit of 8,000 characters (spec 02) is tuned in spec 25 after measuring real search results.

## 11. Milestones

1. **M1** (1 h): the `_truncate` helper, its use in the dispatch step and the warning (4.4.1).
2. **M2** (1 h): `tests/test_agent_truncation.py` (4.4.2).
