# 28. Documentation and Close-Out

- **Roadmap source**: `spec-roadmap.md`, Sprint 6 > Task 6.4 (subtasks 6.4.1 to 6.4.4)
- **Branch**: `docs/documentation-and-closeout`
- **Estimate**: 7.5 h
- **Status**: In progress

## 1. Overview

Finishes the project. It writes the README notes (what failed, what was learned about agentic versus basic retrieval, setup, ingest and run instructions, and the warning that document text is sent to the providers), synchronizes the context documents and the agent configuration with the final code, and verifies a clean setup on a fresh clone with all four gates. This spec also collects the documentation updates that earlier specs deferred.

Business value: the README notes are the project's learning record. The other documents are the instructions future work and AI agents rely on, so they must describe the project as built, not as proposed. The privacy warning matters because a RAG system sends the user's document text to outside services.

Relation to the roadmap: last task of the project. It needs the comparison (spec 26) and the live runs (spec 27), and through them everything before.

## 2. Goals and Non-Goals

**Goals**
- A complete `README.md`: setup, ingest, usage, safety model, privacy warning, notes and known limits.
- Context documents and agent configuration that match the code and agree with each other.
- A verified fresh-clone setup with the four gates passing and a clean repository.

**Non-goals**
- New features or code changes beyond small corrections found while syncing.
- CI, deployment or Docker.
- Re-running the experiments (specs 25 to 27).

## 3. Functional Requirements

**README (subtask 6.4.1)**
1. `README.md` keeps its title, level and goal lines and its "You'll learn" text, and replaces the placeholder `(fill in as you build)` with the sections below. A search for that placeholder finds nothing.
2. **Setup**: the commands from `code-build.md` (create the venv, install runtime and dev dependencies, editable install, `.env` from `.env.example`). **Ingest**: how to put documents in `CORPUS_DIR`, build the index with `scripts/ingest.py`, rebuild it, and what the summary and exit codes mean. **Usage**: the CLI forms (single question, interactive, `-v`, `-vv`) and the exit codes including 5 and 6.
3. **Sample corpus**: how to recreate the throwaway sample documents on a fresh clone, because `data/` is git-ignored (see section 10).
4. **Safety model**: one read-only tool, ingestion separate from the agent, corpus-confined reads, untrusted document text, caps, and what is out of scope.
5. **Privacy warning** (inferred, in the roadmap): the text of every document that is indexed is sent to the embedding provider at ingest, each question is sent to the embedding provider at search time, and retrieved passages are sent to the LLM provider as part of the prompt. The user must only index documents they are willing to send. With a local embedder only the second and third parts apply, according to the choice in spec 05.
6. **Notes: what failed / what I learned**: at least five concrete entries, each "what happened, why, what I did". Topics to cover where they occurred: what the comparison showed about agentic versus basic retrieval (pointing at `docs/comparison.md`); what chunk size and `TOP_K` measurements showed (pointing at `docs/retrieval-decisions.md`); how the real model behaved on rewrites, "not found" answers and the injected document (pointing at `docs/transcripts/`); PDF extraction surprises; Windows path or install surprises; and any scenario that was not demonstrated.
7. **Known limits**, each stated plainly: full rebuild only, no incremental updates (spec 10); a rebuilt index is not picked up until restart (specs 13 and 22); scanned PDFs are skipped and there is no OCR (spec 06); links inside the corpus are skipped (spec 06); the index is loaded into memory (spec 09); an index or corpus file replaced by someone with local access is outside the threat model (spec 09); relevance is judged by the same model that answers (spec 20); the citation check only logs a warning (spec 20); scripted tests do not prove real model behavior (spec 24); the comparison has few questions and one run each (spec 26); and the check-then-use window between discovery and loading (spec 06).
8. The README tells the user to point `CORPUS_DIR` only at documents they are willing to index and send to the providers, and never at a folder of irreplaceable or sensitive files without understanding that.

**Document sync (subtask 6.4.2)**
9. `context/project-overview.md`: the status is updated; every open question is marked resolved with a pointer to its decision (the corpus and the retrieval stack in spec 05 and `docs/retrieval-decisions.md`, the LLM provider in spec 15 and `docs/llm-provider.md`, the relevance check in spec 20, the chunking values in spec 25, the fair comparison in specs 24 and 26); the suggested stack is replaced by the final stack.
10. `context/project-structure.md` and `context/code-build.md` match the final layout, module list, commands, environment variables and exit codes (including `EXIT_INDEX = 5` and `EXIT_EMBEDDING = 6`); every file named in them exists and every source file is named in them. `context/coding-standards.md` is updated for any rule that changed during implementation.
11. The items that earlier specs flagged for the documents are reconciled, each ticked in the pull request: the `build_default_registry(settings, embedder, store, ...)` signature (spec 14); the final location of `clean_text` after the import-cycle decision (spec 12); the read-only `ReadableStore` split and `SearchBudget` in `tools/search_documents.py` (specs 09 and 13); the `retrieval/citations.py` additions (spec 20); the new constants `MAX_QUERY_CHARS` and `EMBEDDING_BATCH_SIZE` (specs 08 and 13); a `min_score` setting if spec 25 adopted a threshold; the scripts `eval_retrieval.py`, `run_live.py`, `scan_transcripts.py` and `compare_basic_vs_agentic.py`; and the test helper modules (`tests/helpers.py`, `tests/scenario_data.py`).
12. `context/current-feature.md` and `context/feature-history.md` reflect the completed work. In `spec-roadmap.md`, every ticked subtask is marked, the Open Questions section shows what was decided and where, and each spec's `Status` is set to match the roadmap (never backward).

**Agent configuration (subtask 6.4.3)**
13. `.claude/rules/python-standards.md` and its mirror `.agents/rules/python-standards.md` are updated: "proposed layout" and "to confirm" wording is removed, the chosen stack (embedder, store, PDF extractor, LLM provider, validation library) is added, and the layout matches the code. The `code-scanner` agent definitions (`.claude/agents/code-scanner.md` and `.agents/agents/code-scanner/agent.md`) are updated to match (ingestion safety, retrieval, prompt injection through documents, secret and privacy leaks, error-handling gaps, standards violations).
14. `CLAUDE.md` and `AGENTS.md`: the status is updated, the "open decisions" section is replaced by the final decisions, the planned-command wording is removed because the commands exist, and any changed command or path is corrected. The sentence "the enclosing git repository may be rooted above this folder" in `CLAUDE.md`, `AGENTS.md`, `context/ai-interaction.md` and `.claude/rules/build.md` (and its `.agents/` twin) is reconciled with the project having its own repository (spec 01); the rule to stage explicit paths stays. All of these agree with `context/coding-standards.md`. This item is inferred; the source files do not mention it.

**Fresh-clone check (subtask 6.4.4)**
15. After the work is committed on its branch (with the user's approval), clone the repository to a new folder, work in this project's folder, and run the setup commands and the four gates from a new `.venv`: `pytest -q`, `ruff check .`, `ruff format --check .`, `mypy src`. All pass. Live tests are skipped by default, and tests that need link permissions are skipped with a visible reason.
16. Repository hygiene: `git ls-files` restricted to this project folder lists no `.env`, `.venv/`, `data/` contents, cache folders or `graphify-out/`, and `git status` is clean after the run. The `.claude/` and `.agents/` folders follow the project's existing rule (kept out of git).
17. Any gate that fails on the clone but not locally is fixed (for example a missing dependency pin or an ignored file) and the fresh-clone check is repeated from the start.

## 4. Non-Functional Requirements

- **Accuracy**: no document describes a module, command, setting or behavior that does not exist; verified by a checklist walk-through in the pull request.
- **Reproducibility**: the setup instructions work from a clean clone without extra steps.
- **Honesty**: the notes record real failures and not-demonstrated scenarios, including ones not fixed.
- **Privacy**: the README states plainly what text leaves the machine.
- **Consistency**: the context documents, the rules, `CLAUDE.md` and `AGENTS.md` do not contradict each other.

## 5. User Stories

**US-1: New reader**
- Given someone who has never seen the project
- When they read `README.md`
- Then they can set it up, ingest the sample documents, ask a question, and understand what is sent to which provider.

**US-2: Right guidance for AI agents**
- Given an AI coding agent opening the repository
- When it reads `CLAUDE.md`, `AGENTS.md` and the rules
- Then nothing says "proposed", "to confirm" or "not started", and the stack matches the code.

**US-3: Clean clone**
- Given a fresh clone
- When the setup commands and the four gates run
- Then all succeed and the tree stays clean.

**US-4: Learning record**
- Given the notes section
- When a reader follows a conclusion
- Then it points at a row in the comparison, the retrieval measurements or a transcript.

## 6. Dependencies

- Specs 26 (the comparison and its findings) and 27 (the live transcripts and findings list). Through them, specs 01 to 25.
- Libraries: none new.
- External: `git`, and the user's approval to commit before the fresh-clone check.

## 7. Data Model and Key Entities

Not applicable. The artifacts are documents: `README.md`, `context/*.md`, `context/specs/spec-roadmap.md` and the spec status lines, `.claude/rules/python-standards.md`, `.agents/rules/python-standards.md`, both `code-scanner` definitions, `CLAUDE.md` and `AGENTS.md`.

## 8. Interface Contracts

Final verification commands (PowerShell, from this project's folder in a fresh clone):

| Step | Command | Expected |
|---|---|---|
| Create environment | `python -m venv .venv` | `.venv` exists |
| Runtime deps | `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` | succeeds |
| Dev deps | `.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt` | succeeds |
| Editable install | `.\.venv\Scripts\python.exe -m pip install -e .` | succeeds |
| Tests | `.\.venv\Scripts\python.exe -m pytest -q` | all pass, live tests skipped |
| Lint | `.\.venv\Scripts\python.exe -m ruff check .` | no findings |
| Format | `.\.venv\Scripts\python.exe -m ruff format --check .` | no changes needed |
| Types | `.\.venv\Scripts\python.exe -m mypy src` | no errors |
| Hygiene | `git ls-files` (this folder) and `git status` | no forbidden files; clean |

## 9. Edge Cases and Error Handling

- **A gate fails on the clone but not locally**: fix the cause here (a missing pin, an ignored file) and rerun the check from the start.
- **Documents that disagree**: the code and `project-overview.md` win; fix the other document.
- **Link tests skip on the clone**: acceptable only if the README records when they last ran.
- **Editing the `code-scanner` agent files**: a hook rejects partial edits to protected frontmatter, so the whole frontmatter must be rewritten from the first line.
- **The sample corpus is missing on the clone**: only the live scripts need it; the offline tests build their own in `tmp_path`.
- **Uncommitted work**: a clone contains only committed files, so the check is meaningless until the work is committed, and committing needs the user's approval.
- **Stale statements in the notes**: any claim about the comparison or the transcripts is checked against the files it cites.

## 10. Open Questions and Assumptions

- **Assumption (inferred)**: updating the agent configuration (requirements 13 and 14) belongs in this spec, although the source files do not mention it, because stale rules would mislead future work (roadmap subtask 6.4.3 is itself marked inferred).
- **Assumption (inferred)**: the roadmap housekeeping, the spec statuses and the reconciliation list in requirement 11 are done here, since no other task owns them.
- **Open (sample corpus)**: `data/` is git-ignored, so the throwaway sample documents and the question set's source text are not in the repository. Options: a small `tests`-side writer function that recreates them (the corpus fixture already holds the text), or a checked-in `docs/sample-corpus/` folder. The first keeps one source of truth; the user decides.
- **Open**: whether the live transcripts are committed or kept local (spec 27). They hold only sample data and provider output, so committing is the default.
- **Open**: whether to tag a release or leave the work on the main branch.
- **Open**: the fresh-clone step needs the committed state. Spec 01 (subtask 1.1.6) gives this project its own repository, so the clone is of that repository (if the user created a remote) and contains only this project. If the user kept it local only, clone from the local path.

## 11. Milestones

1. **M1** (2 h): README notes, setup, ingest, usage, privacy warning, known limits (6.4.1).
2. **M2** (2 h): sync the overview, structure, build and standards documents, the deferred reconciliation list, the tracker files and roadmap housekeeping (6.4.2).
3. **M3** (2 h): update both rules files, both `code-scanner` definitions, `CLAUDE.md` and `AGENTS.md` (6.4.3).
4. **M4** (1.5 h): the fresh-clone run of the four gates and the hygiene check (6.4.4).
