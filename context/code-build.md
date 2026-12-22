# Python Environment & Verification Plan (`.venv`)

- **Document**: `context/code-build.md`
- **Component**: Environment, Dependencies, Testing Harness & Quality Gates
- **Target Stack**: Python 3.10+, `.venv` virtual environment, pytest, ruff, mypy
- **Status**: Planned build specification. The project has not started, so file contents below are the intended setup. Update this file as each decision in `project-overview.md` is settled.
- **Enforced by**: `.claude/rules/build.md` and the `guard-python-env.py` hook (mirrored in `.agents/`)

---

## 1. Overview & Philosophy

This project has no compile step. "Building" means creating a clean, reproducible Python environment, building a document index, and running the quality gates against it.

1. **Project-local environment**: every Python command runs through `.venv`. Nothing is installed globally, so this project cannot break (or be broken by) other Python projects on the machine.
2. **Pinned dependencies**: `requirements.txt` (runtime) and `requirements-dev.txt` (test and lint tools) pin exact versions, so a fresh clone behaves the same. Add a package only when the current feature needs it.
3. **Offline, deterministic tests**: the suite uses a fake LLM client, a fake (deterministic) embedder, and temporary folders (pytest `tmp_path`) for the corpus and the index. It costs nothing, needs no API key, never touches the network, never touches real documents, and gives the same result every run.
4. **Safe by construction**: documents may be private. Tests use `tmp_path`. Manual runs use the git-ignored `data/` folder with throwaway sample documents.
5. **Secrets stay out of the repo**: keys live in `.env`; only `.env.example` is committed.
6. **Live runs are opt-in**: the real LLM and embedding API are only used by `python -m agentic_rag`, the ingest script, and tests marked `live`.
7. **Ingest is a separate step**: building the index is run on purpose, before the agent. The agent never builds or changes the index.

```mermaid
flowchart TD
    Sys["System Python 3.10+<br/>(used once)"] -->|python -m venv .venv| Venv[".venv/"]
    Req["requirements.txt<br/>requirements-dev.txt"] -->|pip install -r| Venv
    Venv --> Tests["pytest -q<br/>(fake LLM + fake embedder + tmp_path corpus, offline)"]
    Venv --> Lint["ruff check . / ruff format --check ."]
    Venv --> Types["mypy src"]
    Venv --> Ingest["scripts/ingest.py<br/>(embeds CORPUS_DIR, writes INDEX_DIR)"]
    Venv --> Run["python -m agentic_rag<br/>(real LLM, needs .env, reads INDEX_DIR)"]
    Env[".env<br/>(API keys, model names, CORPUS_DIR, INDEX_DIR, git-ignored)"] --> Ingest
    Env --> Run
    Docs["data/corpus/<br/>(throwaway sample documents, git-ignored)"] --> Ingest
    Ingest --> Index["data/index/<br/>(vector index, git-ignored)"]
    Index --> Run
```

---

## 2. One-Time Setup (PowerShell, from the project root)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install -e .     # makes `python -m agentic_rag` work from src/
Copy-Item .env.example .env   # then put your real API key(s) in .env
New-Item -ItemType Directory -Force data\corpus    # throwaway sample documents for manual runs
```

Planned contents (pin exact versions when each package is first added):

| File | Contents |
|---|---|
| `requirements.txt` | Pinned now (spec 05, see `docs/retrieval-decisions.md` and spec 11): `python-dotenv==1.2.4`, `fastembed==0.9.1` (local embedder, pulls `onnxruntime`), `numpy==2.2.6` (vector math for the `sqlite3` store), `pypdf==7.4.2` (PDF text), `jsonschema==4.26.0` (tool argument validation). Added later when a feature needs it: `httpx` (LLM client). The store is stdlib `sqlite3`, so it adds no package. |
| `requirements-dev.txt` | `pytest`, `ruff`, `mypy`, `types-jsonschema` (plus type stubs for any untyped runtime package). |
| `.env.example` | Required: `LLM_API_KEY=your-key-here`, `MODEL_NAME=<llm-model>`, `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`, `CORPUS_DIR=data/corpus`, `INDEX_DIR=data/index` (relative paths resolve against the project root; use dedicated folders only). Optional commented defaults (`TOP_K`, `CHUNK_SIZE` and `CHUNK_OVERLAP` measured 2026-12-22): `MAX_ITERATIONS=10`, `MAX_SEARCHES`, `TOP_K`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `MAX_CHUNK_CHARS`, `MAX_OBSERVATION_CHARS=8000`, `MAX_INGEST_FILE_BYTES`, `MAX_PDF_PAGES`. `EMBEDDING_API_KEY` stays empty: the chosen embedder (`fastembed`) is local and needs no key. The first ingest run downloads the model (about 63 MB) into an explicit cache folder. |
| `.gitignore` | `.venv/`, `.env`, `.env.*` (`!.env.example`), `data/`, `build/`, `dist/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `.ruff_cache/`, `.mypy_cache/`, `graphify-out/`, `*.egg-info/`, `.agents/`, `.claude/` |

Offline tests need no key, no `CORPUS_DIR` and no `INDEX_DIR`: they build their own corpus and index in `tmp_path`.

---

## 3. Daily Commands

| Action | Command |
|---|---|
| **Run tests** | `.\.venv\Scripts\python.exe -m pytest -q` |
| **Run one test** | `.\.venv\Scripts\python.exe -m pytest -q tests\test_chunker.py -k overlap` |
| **Lint** | `.\.venv\Scripts\python.exe -m ruff check .` |
| **Auto-fix lint** | `.\.venv\Scripts\python.exe -m ruff check . --fix` |
| **Format** | `.\.venv\Scripts\python.exe -m ruff format .` |
| **Format check** | `.\.venv\Scripts\python.exe -m ruff format --check .` |
| **Type check** | `.\.venv\Scripts\python.exe -m mypy src` |
| **Build or rebuild the index** | `.\.venv\Scripts\python.exe scripts\ingest.py` (reads `CORPUS_DIR`, writes `INDEX_DIR`) |
| **Ask the agent (interactive)** | `.\.venv\Scripts\python.exe -m agentic_rag` (answers from the index only) |
| **Ask one question** | `.\.venv\Scripts\python.exe -m agentic_rag "What did I decide about the Q3 budget?"` (`-v` INFO, `-vv` DEBUG) |
| **Compare basic vs. agentic RAG** | `.\.venv\Scripts\python.exe scripts\compare_basic_vs_agentic.py` |
| **Live smoke test** (real LLM and embeddings, opt-in) | `.\.venv\Scripts\python.exe -m pytest -q -m live` |
| **Run scripted live scenario** | `.\.venv\Scripts\python.exe scripts\run_live.py <scenario-id> "<question>" --out out.txt` |
| **Add a dependency** | install it with `.\.venv\Scripts\python.exe -m pip install <pkg>`, then pin it in the right requirements file |

Never call the global `python`, `pip`, `pytest`, `ruff`, or `mypy`. The hook denies it.

Planned CLI exit codes (match project 03): `0` ok, `1` LLM error, `2` usage error, `3` config error, `4` max steps reached, `5` index missing or incompatible, `6` embedding error, `130` interrupted (`Ctrl+C`).

---

## 4. Quality Gates

A feature is ready to commit only when all four pass:

1. **Tests**: `pytest -q` is green. New logic has tests for the happy path and the failure paths listed in [`coding-standards.md`](coding-standards.md) section 9. A feature that touches ingestion needs corrupt, encrypted, empty and oversized document tests. A feature that touches the loop needs no-hit, rewrite-and-retry and `MAX_SEARCHES` tests.
2. **Lint**: `ruff check .` reports nothing.
3. **Format**: `ruff format --check .` reports nothing.
4. **Types**: `mypy src` reports nothing.

Two further checks are done by hand, before a feature that touches ingestion, retrieval or the loop is called done:

- **Scenario review**: run the scenarios from `docs/scenarios.md` (live, opt-in) against the throwaway `data/corpus/` documents: a question needing no search, one answered by a single search, one needing a rewritten query, one the documents cannot answer, and one against a document containing injected instructions. Read the retrieved chunks and the answers. Check that citations match what was retrieved and that "not found" is said when it should be. Save good and bad transcripts under `docs/transcripts/`.
- **Notes**: add what failed and what you learned to `README.md` (this is a project deliverable), including the basic-vs-agentic comparison results.

The planned `pyproject.toml` (`pip install -e .` uses the `[build-system]` and `[project]` tables):

```toml
[build-system]
requires = ["setuptools>=64"]
build-backend = "setuptools.build_meta"

[project]
name = "agentic-rag"
version = "0.1.0"
requires-python = ">=3.10"

[tool.setuptools.packages.find]
where = ["src"]

[tool.ruff]
line-length = 100
target-version = "py310"
# Hook scripts are stdlib-only guard tooling, not part of the package.
extend-exclude = [".claude", ".agents"]

[tool.ruff.format]
# ruff also formats Python code blocks inside Markdown; keep the spec docs as written.
exclude = ["*.md"]

[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP", "S", "T20"]   # T20 flags print(); S flags eval/exec/shell=True

[tool.ruff.lint.per-file-ignores]
"tests/**" = ["S101", "S105", "S106"]       # assert, and fake keys in tests
"src/agentic_rag/cli.py" = ["T201"]         # only cli.py may print
"scripts/**" = ["T201"]                     # helper scripts may print

[tool.mypy]
python_version = "3.10"
strict = true

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
addopts = "-m 'not live' --strict-markers"
markers = [
    "live: marks tests that call a real LLM, embedding API or network (deselected by default)",
]
```

Add further `tests/**` ignores only when a test genuinely needs them, and keep each ignore as narrow as possible. If the chosen vector store or PDF library ships without type hints, add a narrow `[[tool.mypy.overrides]]` for that module instead of loosening `strict`.

---

## 5. Continuous Integration (optional, later)

CI is not needed for a solo learning project. If you add it, use GitHub Actions with a manual `workflow_dispatch` trigger first, then run the same four gates:

```yaml
- uses: actions/setup-python@v5
  with: { python-version: "3.10" }
- run: pip install -r requirements.txt -r requirements-dev.txt
- run: pytest -q && ruff check . && ruff format --check . && mypy src
```

Never put real API keys in CI for the default test run; the suite is offline, and `live` tests stay skipped. CI runners are usually Linux, so tests must not depend on Windows-only behavior, and a vector-store package with native wheels must install on the runner's Python version.

---

## 6. Docker

Not used in this project. Project 06 (coding agent) introduces Docker for sandboxing generated code. Here the agent has read-only retrieval over an index, so its safety comes from the one-tool limit (`search_documents`), the corpus-root checks during ingestion, and the size caps described in `coding-standards.md`. If the chosen vector store runs as a separate server, prefer an embedded or file-based store for this learning project.
