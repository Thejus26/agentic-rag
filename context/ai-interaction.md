# AI Interaction Guidelines: Agentic RAG (Python)

## Communication

- Be concise, direct, and explain concepts simply (like I'm 15) using intuitive, real-world analogies and plain English.
- **Local Toolchain Note**: All Python runs through the project's `.venv` (see [`code-build.md`](code-build.md)). Never use the global `python`, `pip` or `pytest`; the only global use is `python -m venv .venv` to create the environment.
- Explain non-obvious design decisions clearly. This is a learning project, so say *why*, not just *what*. Retrieval choices (chunking, embeddings, query rewriting, the relevance check) and "who decides when to search" deserve the most explanation.
- Ask before large refactors or architectural changes.
- Don't add features or dependencies not in the project scope ([`project-overview.md`](project-overview.md)). No agent frameworks (LangGraph, CrewAI, LangChain, LlamaIndex, etc.).
- Don't add a capability the overview does not list. Write, delete and execute tools are out of scope for the agent; ask first if one ever seems necessary.
- Never delete files without explicit confirmation.
- Open decisions (corpus, embedding model, vector store, LLM provider, chunking) are the user's to make. Lay out the options and trade-offs, recommend one, and wait for the answer before building on it.

---

## Working With Documents (Development Safety)

This project reads and indexes the user's documents, so the build process must not put real or private files at risk.

- Develop and test only against throwaway data: pytest's `tmp_path` in tests and the git-ignored `data/` folder with sample documents for manual runs.
- Never point `CORPUS_DIR` at a folder with the user's real documents, and never ingest one without the user's explicit say-so. Real documents may contain private data that would be sent to the embedding and LLM providers.
- Never commit a private corpus or a built index. Keep `data/` git-ignored.
- Never write a test or script that modifies, moves or deletes documents. Ingestion only reads the corpus. It writes only to the index folder.
- Do not read files outside this project folder unless the user asks.
- Hostile-document tests (injected instructions, corrupt or encrypted PDFs, huge files) use files created inside `tmp_path`, so nothing real is involved.

---

## Workflow

This is the standard workflow used for every feature, tool, or bug fix:

1. **Document** - Document the feature/task in `context/current-feature.md`.
2. **Branch** - Create a new git branch for the feature/fix (e.g., `feature/[feature-name]` or `fix/[fix-name]`).
3. **Implement** - Implement the feature/fix adhering to [`coding-standards.md`](coding-standards.md) and the module boundaries in [`project-structure.md`](project-structure.md).
4. **Verify** - Run the quality gates through `.venv`: `pytest`, `ruff check`, `ruff format --check`, `mypy src`. Tests use a fake LLM client, a fake embedder and a temporary corpus and index, and never call a real API.
5. **Iterate** - Refine retrieval logic, prompts, error messages, and tool descriptions as needed.
6. **Commit** - Only after the code is verified and the gates pass.
7. **Merge** - Merge into `master` (or `main`).
8. **Delete Branch** - Clean up the feature branch once merged.
9. **Review** - Review generated code periodically and on demand.
10. **Update Tracker** - Mark as completed in `context/current-feature.md` and add an entry to history.
11. **Learn** - Add what failed and what you learned to the project `README.md` ("Notes" section).

> Do NOT commit without permission and until the verification criteria pass. If tests or lint checks fail, resolve the issues first.

---

## Branching

- Create a new branch for every feature or fix.
- Name branches following the pattern:
  - `feature/[feature-name]` (e.g., `feature/chunker`, `feature/search-documents-tool`)
  - `fix/[fix-name]` (e.g., `fix/rewrite-loop`, `fix/encrypted-pdf-crash`)
  - `refactor/[module-name]` (e.g., `refactor/vector-store`)
- Ask to delete the branch once merged into `master` (or `main`).
- The enclosing git repository may be rooted above this folder. Always stage explicit paths inside this project; never `git add .` or `git add -A` from a parent directory.

---

## Commits

- Ask before committing (do not auto-commit).
- Use Conventional Commits format (`feat:`, `fix:`, `docs:`, `style:`, `refactor:`, `test:`, `chore:`).
  - Example: `feat(ingest): add overlapping chunker`
  - Example: `fix(retrieval): stop rewrite loop at MAX_SEARCHES`
  - Example: `test(agent): cover a question the documents cannot answer`
- Keep commits atomic and focused (one logical change per commit).
- Never include AI attribution watermarks in commit messages.
- Never commit `.env`, `.venv/`, `data/` contents (corpus or index), caches, or API keys.

---

## When Stuck

- If something is not resolving after 2–3 attempts, stop and explain the issue clearly.
- Avoid trial-and-error guessing with the provider's message and tool-result format, or with an embedding or vector-store API. Read the official docs (use `/research`) and compare against the exact request/response in the error.
- Retrieval quality problems (wrong chunks, missed answers) are measured, not guessed at: write a small test or a script over a few known questions and look at the retrieved chunks before changing chunk size, `TOP_K` or prompts.
- Ask for clarification if the corpus, provider, models, store or tool behavior is ambiguous.

---

## Code Changes

- Make minimal, targeted changes to accomplish the task.
- Do not refactor unrelated modules unless explicitly asked.
- Avoid unnecessary dependencies. Every package added to `requirements.txt` needs a reason.
- Maintain the module boundaries and naming conventions in [`project-structure.md`](project-structure.md).
- Changing the chunking settings or the embedding model invalidates existing indexes. Say so, and make sure the index records the settings it was built with.
- Any change to the corpus-path checks in `ingest/` needs a matching hostile-path test in the same commit.

---

## Code Review & Quality Checklist

Review code periodically against [`coding-standards.md`](coding-standards.md), specifically ensuring:

- **Least Privilege & Corpus Safety**:
  - The agent's only capability is retrieval (`search_documents`). No tool exists to write, delete, move, execute or re-index.
  - Ingestion reads only files under the corpus root. Paths are resolved and checked with `Path.is_relative_to`, and symlinks out of the corpus are refused, with tests proving it.
- **Agentic Retrieval**:
  - The model, not the code, decides whether to search, with what query, and whether to retry with a rewritten one.
  - Searches per question are bounded by `MAX_SEARCHES`, and the loop by `MAX_ITERATIONS`.
  - A relevance check happens before answering, and a weak result leads to a rewrite or an honest "not found".
  - Answers cite retrieved chunks, and never cite something that was not retrieved.
- **Agent-Loop Correctness**:
  - The loop ends cleanly on a final answer.
  - Every tool request has a matching tool result in the history, in the right order.
- **Tool Safety**:
  - No `eval`, `exec`, `os.system`, `shell=True`, `pickle.loads` or `yaml.load` on model-controlled input or document text.
  - Tool arguments are validated against the tool's JSON schema before execution.
  - Document text is treated as untrusted data: kept in the tool-result role, cleaned, capped, and never allowed to change the agent's rules.
  - Every network call (the LLM API and the embedding API) has a timeout.
- **Error Architecture**:
  - Exceptions come from the `RagError` hierarchy. No bare `except:`, no silent `except Exception: pass`.
  - Tool failures and no-hit searches are returned to the model as a tool result instead of crashing the loop.
  - One bad document never aborts a whole ingest run.
- **Secrets & Privacy**:
  - API keys come from `.env`, never from source, logs, tests, or commits.
  - Document contents and absolute host paths are not written to logs. The README tells the user that retrieved text and chunks are sent to the providers.
- **Logging**:
  - `logging` module with tool name, rewritten query, hit count and latency. Document names are sanitized before logging. `print()` only in `cli.py`.
- **Tests**:
  - Offline, fake LLM client, fake embedder, temporary corpus and index, failure paths covered.
