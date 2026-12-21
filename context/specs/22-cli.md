# 22. CLI

- **Roadmap source**: `spec-roadmap.md`, Sprint 5 > Task 5.2 (subtasks 5.2.1 to 5.2.5)
- **Branch**: `feature/cli`
- **Estimate**: 8 h
- **Status**: Not started

## 1. Overview

The user-facing entry point, `python -m agentic_rag`. It reads a question (from the command line or an interactive prompt), builds the settings, embedder, store, LLM client, registry and agent, opens the index and checks that it matches the embedder, prints the cited answer, configures logging, and turns every expected failure into a clear message and exit code. It is the only library module that prints or prompts.

Business value: the first point where the agent can be used on real questions. It also owns the startup check that keeps a missing, empty or mismatched index from turning into confusing answers: the user is told to run `scripts/ingest.py`.

Relation to the roadmap: second task of Sprint 5. It wires almost everything built before it (specs 02, 08, 09, 14 to 21). The live runs (spec 27) and the README (spec 28) use it.

## 2. Goals and Non-Goals

**Goals**
- Single-question mode and an interactive mode (the interactive mode is inferred; `code-build.md` shows both).
- Wiring of `Settings`, `EmbeddingClient`, the read-only store, `LLMClient`, the registry and `Agent`.
- A startup index check with its own exit code and a message pointing at `scripts/ingest.py`.
- Logging set up in one place, and `print` only here and in `scripts/`.
- Clear one-line errors, stable exit codes, no tracebacks and no secrets.

**Non-goals**
- A GUI or web interface.
- Running ingestion from the CLI. Ingestion is a separate step and the agent has no way to start it.
- Choosing a different corpus or index folder on the command line (they come from `CORPUS_DIR` and `INDEX_DIR`).
- Saving transcripts from the program (spec 27 captures them with a script).

## 3. Functional Requirements

**Arguments and wiring (subtask 5.2.1)**
1. `cli.py` defines `main(argv: Sequence[str] | None = None, *, input_fn: Callable[[str], str] = input, settings_factory: Callable[[], Settings] = load_settings, embedder_factory: Callable[[Settings], EmbeddingClient] = build_embedding_client, llm_factory: Callable[[Settings], LLMClient] = build_llm_client) -> int`. `__main__.py` calls `sys.exit(main())`. The factories exist so tests can pass `FakeEmbedder` and `FakeLLM` and a settings object that does not read a real `.env`.
2. Arguments (`argparse`): an optional positional `question` (one string); `-v` / `--verbose`, repeatable (none: `WARNING`; `-v`: `INFO`; `-vv`: `DEBUG`). There are no arguments that change the corpus, the index, the limits or the tool set.
3. Startup order: parse arguments; configure logging (requirement 8); `settings_factory()`; `embedder_factory(settings)`; build the expected `IndexMetadata` from the settings and the embedder (`embedding_model=embedder.model_name`, `dimension=embedder.dimension`, `chunk_size`, `chunk_overlap`, `SCHEMA_VERSION`); `open_store(settings.index_dir, expected)` (requirement 10); `llm_factory(settings)`; create `SearchBudget(settings.max_searches)` and `CitationLog()`; `build_default_registry(settings, embedder, store, budget=budget, citations=citations)` (spec 14); `Agent(llm, registry, system_prompt=SYSTEM_PROMPT, max_iterations=settings.max_iterations, max_observation_chars=settings.max_observation_chars, citations=citations)`.
4. With a `question` argument: run it once, print the answer to `stdout`, return 0. A question that is empty or whitespace only is a usage error (exit 2).
5. Without a `question`: interactive mode. Print a banner to `stdout` (the number of indexed passages and how to quit; no absolute path), then loop: prompt `> `, read a line with `input_fn`; an empty line is ignored; `exit`, `quit` or end of input (`EOFError`) ends the loop with exit code 0; any other line goes to `agent.run` and the answer is printed. The history is kept between lines, and each `run` starts with a fresh search budget and citation log (spec 16).
6. After a `MaxIterationsError` in interactive mode, print the message and call `agent.reset()` before the next prompt. After an `LLMError`, print the message and continue (the agent has already restored its history).
7. The answer is printed exactly as the model returned it. Output uses replacement for characters the console cannot show, so a Windows console never crashes the program.

**Logging and print policy (subtask 5.2.2)**
8. `cli.py` configures logging once, with `logging.basicConfig(level=..., format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr, force=True)`; `force=True` lets tests reconfigure it. No other module configures logging, adds handlers or sets levels (spec 19).
9. `print` is used only in `cli.py` and in `scripts/`. `pyproject.toml` ignores ruff rule `T201` for `src/agentic_rag/cli.py` and `scripts/*.py` only, and `ruff check .` passes. A static test fails if `print(` appears under `src/agentic_rag/` outside `cli.py`.

**Index check at startup (subtask 5.2.3)**
10. A missing, empty or mismatched index is detected by `open_store` (spec 09), which raises `RetrievalIndexError` for: a missing folder or unreadable files, an empty index, a different embedding model, a different vector size, different chunk settings, and an unknown format version. The CLI catches it, prints `Error: <message>` followed by a second line `Build or rebuild the index with: .\.venv\Scripts\python.exe scripts\ingest.py`, and exits with `EXIT_INDEX` (5, inferred; `code-build.md` section 3 asks for a code for this case). It never shows a traceback and never starts the agent.
11. The message names the problem only (never an absolute path, a stored value or a model name beyond what spec 09 allows).

**Error mapping (subtask 5.2.4)**
12. Exit codes: `EXIT_OK = 0`; `EXIT_LLM_ERROR = 1` (`LLMError`); `EXIT_USAGE = 2` (argparse default and a blank question); `EXIT_CONFIG = 3` (`ConfigError`); `EXIT_MAX_STEPS = 4` (`MaxIterationsError` in single-question mode); `EXIT_INDEX = 5` (requirement 10, inferred); `EXIT_EMBEDDING = 6` (`EmbeddingError` at startup, for example while reading the embedder's vector size, inferred); `EXIT_INTERRUPTED = 130`.
13. Error messages go to `stderr`, in fixed wording, with no traceback, key, header or absolute path: `Error: the model API timed out`, `Error: the model API rate limit was reached`, other `LLMError`s as `Error: <message>` (their wording is fixed, spec 15), `Error: <message>` for `EmbeddingError` and `ConfigError` (fixed wording naming variables only, specs 02 and 08), and `Error: the agent used all <n> steps without finishing`.
14. `KeyboardInterrupt` ends the program with exit code 130 and the message `Interrupted.`; the agent state is discarded.
15. A search-time `EmbeddingError` or `RetrievalIndexError` never reaches the CLI during a run: the loop turns it into an observation (specs 11, 13 and 17).

**Entry point and tests (subtask 5.2.5)**
16. `src/agentic_rag/__main__.py` exists, so `.\.venv\Scripts\python.exe -m agentic_rag` starts from the venv.
17. `tests/test_cli.py` uses `FakeLLM` through `llm_factory`, `FakeEmbedder` through `embedder_factory`, a `settings_factory` built with `make_settings` (spec 13), a small real index written to `tmp_path` with `create_store` and `FakeEmbedder` vectors, and `capsys` and `caplog`. It covers: a single question answered after a search; the exact output; `-v` and `-vv` setting the root level; interactive mode with two questions and then `exit`, with context kept; interactive mode ending on EOF; an empty line ignored; a blank question giving exit 2; each exit code (`LLMTimeoutError`, `RateLimitError` and `APIError` giving 1, a missing `LLM_API_KEY` giving 3 with the variable name only, `MaxIterationsError` giving 4 in single mode and a continuing prompt in interactive mode, an `EmbeddingError` from the embedder at startup giving 6, `KeyboardInterrupt` giving 130); the index cases: a missing folder, an empty index, an index built with another embedding model name, another vector size and other chunk settings, each giving exit 5 with the second hint line and no traceback; no `Traceback` text in `stderr` for any error; the API key never printed; no absolute `tmp_path` text in `stdout` or `stderr`; a console-unfriendly character in the answer not crashing; and the static `print` test. One subprocess test runs `sys.executable -m agentic_rag --help` and expects exit 0.

## 4. Non-Functional Requirements

- **Safety**: the CLI gives the agent no way to ingest, write or delete: it passes the read-only store type and the default registry only.
- **Privacy**: `stdout` and `stderr` never contain the API key, request data, passage text beyond the answer, or absolute host paths.
- **Usability**: every failure names what went wrong in one line and, for an index problem, the command to fix it.
- **Isolation**: `cli.py` is the only module that prints, prompts or configures logging.
- **Typing**: `mypy --strict` passes.

## 5. User Stories

**US-1: One-off question**
- Given a valid `.env` and an index built by `scripts/ingest.py`
- When the user runs `python -m agentic_rag "What did we budget for Q2?"`
- Then the cited answer is printed and the exit code is 0.

**US-2: Index not built**
- Given `INDEX_DIR` does not exist yet
- When the program starts
- Then it prints `Error: the document index was not found, run scripts/ingest.py` and the command to run, and exits with 5, without a traceback.

**US-3: Changed embedding model**
- Given the index was built with one embedding model and `EMBEDDING_MODEL` now names another
- When the program starts
- Then it refuses with the index message and exit code 5, and no question is sent to the model.

**US-4: Conversation**
- Given interactive mode
- When the user asks a question and then a follow-up
- Then the follow-up sees the first exchange, and each question gets a fresh search budget.

## 6. Dependencies

- Specs 21 (`SYSTEM_PROMPT`), 14 (default registry), 19 (logging grammar), 15 (LLM client) and 09 (`open_store`, `IndexMetadata`, `SCHEMA_VERSION`).
- Also used: specs 02 (`Settings`, `ConfigError`), 08 (`EmbeddingClient`), 13 (`SearchBudget`, `make_settings`), 16 to 18 and 20 (the agent and its guards, `CitationLog`).
- Libraries: standard library (`argparse`, `logging`, `sys`).
- External: none for the tests; a real LLM and embedder for real use.

## 7. Data Model and Key Entities

None persisted. Exit-code constants: `EXIT_OK`, `EXIT_LLM_ERROR`, `EXIT_USAGE`, `EXIT_CONFIG`, `EXIT_MAX_STEPS`, `EXIT_INDEX`, `EXIT_EMBEDDING`, `EXIT_INTERRUPTED`.

## 8. Interface Contracts

| Invocation | Behavior |
|---|---|
| `python -m agentic_rag "question"` | single question, answer on `stdout` |
| `python -m agentic_rag` | interactive prompt |
| `python -m agentic_rag -v "question"` | also logs `INFO` lines to `stderr` |
| `python -m agentic_rag -vv "question"` | `DEBUG` lines |

| Exit code | Meaning |
|---|---|
| 0 | success, or a normal end of interactive mode |
| 1 | `LLMError` |
| 2 | usage error |
| 3 | `ConfigError` |
| 4 | step limit reached (single-question mode) |
| 5 | index missing, empty or mismatched (inferred) |
| 6 | `EmbeddingError` at startup (inferred) |
| 130 | interrupted |

```python
def main(argv: Sequence[str] | None = None, *, input_fn: Callable[[str], str] = input,
         settings_factory: Callable[[], Settings] = load_settings,
         embedder_factory: Callable[[Settings], EmbeddingClient] = build_embedding_client,
         llm_factory: Callable[[Settings], LLMClient] = build_llm_client) -> int: ...
```

## 9. Edge Cases and Error Handling

- **Question that is only whitespace**: treated like an empty line in interactive mode, and a usage error with exit 2 in single mode.
- **Console encoding problems on Windows**: characters the console cannot show are replaced, so the program does not crash.
- **Very long answers**: printed in full.
- **`input_fn` raising other exceptions**: not caught (tests only use `EOFError`).
- **Two logging configurations in one process** (tests): `force=True` lets them reconfigure.
- **Index rebuilt while the CLI is running**: not picked up until restart (recorded in `README.md` as a known limit, spec 28).
- **No network at startup with a hosted embedder**: reading the vector size may need one embedding call, so an offline start can fail with exit 6 before the index message appears (see section 10).
- **A question the documents cannot answer**: not an error; the model says so and the exit code is 0.

## 10. Open Questions and Assumptions

- **Assumption (inferred)**: interactive mode and `-v` / `-vv` are included because `code-build.md` section 3 lists them; the roadmap says only "single question; an interactive prompt is inferred".
- **Assumption (inferred)**: two new exit codes, 5 for index problems and 6 for embedding errors at startup. `code-build.md` section 3 should be updated to list them when this is built. The ingest script (spec 10) exits with 1 for the same underlying errors, because it is a different program; harmonizing the two is optional.
- **Open (ordering)**: `IndexMetadata` needs the embedder's vector size, which for a hosted embedder costs one embedding call (spec 08 requirement 5). That call happens before `open_store`, so an offline user with no index sees an embedding error instead of "index not found". A fix is a cheap existence check on `INDEX_DIR` before reading the size, or storing the size in the index and comparing only the model name first; either needs a small change to spec 09.
- **Assumption**: no confirmation prompt exists, because the agent has no tool that changes anything.
- **Assumption**: the banner shows the number of indexed passages, not paths, so transcripts can be shared.
- **Open**: whether to show each tool call to the user as it happens (a `--trace` style output). The sources do not ask for one; the `search` log lines (spec 19) with `-v` serve this purpose.

## 11. Milestones

1. **M1** (2.5 h): argument parsing, wiring, single-question and interactive modes (5.2.1).
2. **M2** (1 h): logging setup in `cli.py` and the print policy with ruff exemptions (5.2.2).
3. **M3** (1.5 h): the startup index check and its exit code (5.2.3).
4. **M4** (1.5 h): error and exit-code mapping (5.2.4).
5. **M5** (1.5 h): `__main__.py` and `tests/test_cli.py` (5.2.5).
