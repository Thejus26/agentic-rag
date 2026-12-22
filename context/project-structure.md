# Project Structure & Repository Layout: Agentic RAG

- **Document**: `context/project-structure.md`
- **Component**: Architecture, Repository Layout & Module Organization
- **Reference Documents**: [`project-overview.md`](project-overview.md), [`coding-standards.md`](coding-standards.md), [`code-build.md`](code-build.md), [`ai-interaction.md`](ai-interaction.md)
- **Target Architecture**: Small Python 3.10+ package with a hand-written tool-calling loop (no framework), reusing the core loop from `01-tool-calling-assistant`, plus a separate ingestion pipeline that builds a vector index and a read-only `search_documents` tool over it
- **Status**: Proposed layout. No code exists yet. The embedder (`fastembed`), the store (`sqlite3` + `numpy`) and the PDF extractor (`pypdf`) are decided (`docs/retrieval-decisions.md`); the LLM provider and some module names are provisional until the remaining open questions in `project-overview.md` are settled. Update this file whenever a module is added, moved, or removed.

---

## 1. Overview & Architectural Principles

The project is a plain Python loop that answers questions over the user's own documents: send a question to an LLM API, let the model decide whether to call `search_documents`, run the search against the index, feed the ranked chunks back, and repeat (rewriting the query, searching again) until the model answers with citations or the step limit is reached. A separate ingestion step turns PDFs and notes into the index before the agent ever runs. The layout keeps each job in its own small module so the loop stays easy to read, ingestion stays offline and deliberate, and the agent's only power is searching.

The package is named `agentic_rag`. The agentic behavior comes from the system prompt, the single `search_documents` tool, the retrieval helpers and the loop limits, not from a framework.

Principles:
1. **One job per module**: the loop, the LLM client, the embedder, the store, ingestion, retrieval and the CLI do not mix.
2. **Dependencies point one way**: `cli -> agent -> llm / tools -> retrieval -> store / embeddings -> config / errors`. Lower layers never import higher ones.
3. **Ingestion is separate from the agent**: `ingest/` reads the corpus and writes the index. The agent and its tools import neither `ingest/` nor any write API of the store.
4. **Least privilege**: the only tool is `search_documents`. No write, delete, execute or filesystem tool exists, so the model cannot ask for one.
5. **The LLM, the embedder and the store are replaceable**: each sits behind a small protocol (`LLMClient`, `EmbeddingClient`, `VectorStore`), so tests can pass in scripted fakes.
6. **Document text is untrusted**: text from chunks is cleaned and capped, stays in the tool-result role, and never changes the agent's rules.
7. **Agent decides retrieval**: nothing in the code forces or skips a search.

```
Ingestion (run on purpose)                    Agent (answers questions)
+---------------------------+      +-------------------------------------------+
|  scripts/ingest.py        |      |  cli.py   question / printed answer       |
|  ingest/ load -> chunk -> |      +--------------------+----------------------+
|  clean -> embed -> index  |                           |
+------------+--------------+      +--------------------v----------------------+
             |                     |  agent.py  tool-calling loop:             |
             |                     |  history, MAX_ITERATIONS, MAX_SEARCHES,   |
             |                     |  stop, truncation, logging                |
             |                     +----------+--------------------+-----------+
             |                                |                    |
             |                     +----------v---------+  +-------v-----------------+
             |                     |  llm.py            |  |  tools/                 |
             |                     |  LLMClient         |  |  registry,              |
             |                     +--------------------+  |  search_documents       |
             |                                             +-------+-----------------+
             |                                                     |
             |                                             +-------v-----------------+
             |                                             |  retrieval/             |
             |                                             |  query embed, rank,     |
             |                                             |  cite, relevance helpers|
             |                                             +-------+-----------------+
             |                                                     |
+------------v-----------------------------------------------------v-----------------+
|  embeddings.py (EmbeddingClient)   store.py (VectorStore: .db file on disk)         |
+------------------------------------------------+------------------------------------+
                                                 |
+------------------------------------------------v------------------------------------+
|  config.py (env, corpus/index roots, limits)   errors.py   models.py   logtext.py   |
+-------------------------------------------------------------------------------------+
```

---

## 2. Repository Layout

```
04-agentic-rag/
├── .claude/                  # Claude Code config: settings, hooks, rules, skills, agents (git-ignored)
├── .agents/                  # Same configuration for the other agent runtime (git-ignored)
├── context/                  # Project documentation (this folder)
│   ├── project-overview.md
│   ├── project-structure.md
│   ├── coding-standards.md
│   ├── code-build.md
│   ├── ai-interaction.md
│   ├── current-feature.md    # the feature being built (managed by /feature)
│   ├── feature-history.md    # archive of completed features
│   ├── research/             # (planned) research prompts for /research
│   └── specs/                # (planned) spec-roadmap.md (task list) + feature specs
├── docs/                     # (planned) write-ups and saved live runs
│   ├── llm-provider.md       # LLM request/reply formats and model choice
│   ├── retrieval-decisions.md# embedding model, vector store, chunking, relevance-check choices
│   ├── scenarios.md          # scenario definitions and coverage map
│   └── transcripts/          # findings + live transcripts + basic-vs-agentic comparison
├── scripts/                  # helper scripts (may print)
│   ├── ingest.py             # builds or rebuilds the index from CORPUS_DIR
│   ├── run_live.py           # captures a live run
│   └── compare_basic_vs_agentic.py  # runs the fixed question set through both modes
├── data/                     # throwaway sample corpus and built index (git-ignored)
│   ├── corpus/
│   └── index/
├── src/
│   └── agentic_rag/
│       ├── __init__.py
│       ├── __main__.py       # `python -m agentic_rag` -> cli.main()
│       ├── cli.py            # entry point; the only library module that prints or prompts
│       ├── agent.py          # SYSTEM_PROMPT + Agent tool-calling loop (agentic retrieval)
│       ├── llm.py            # LLMClient protocol, one concrete provider client, build_llm_client
│       ├── embeddings.py     # EmbeddingClient protocol, fastembed-based embedder, build_embedding_client
│       ├── store.py          # VectorStore protocol, SQLite store (sqlite3 + numpy), index metadata (embedder + chunking)
│       ├── logtext.py        # log-safe text sanitization (queries and document names are untrusted)
│       ├── text.py           # clean_text: strip control/invisible chars, collapse whitespace, cap length (stdlib only)
│       ├── config.py         # env loading, Settings, defaults (limits, timeout, retries, chunking, top-k)
│       ├── errors.py         # RagError hierarchy
│       ├── models.py         # shared data types: Message, ToolRequest, ToolResult, ToolSchema, LLMResponse,
│       │                     #   Chunk, SearchHit, Citation
│       ├── ingest/
│       │   ├── __init__.py   # ingest_corpus(settings, ...) -> IngestReport
│       │   ├── discover.py   # walk the corpus root, keep supported types, enforce is_relative_to
│       │   ├── loaders.py    # PDF and text/Markdown loaders (per-page text, size and page caps)
│       │   ├── chunker.py    # chunk_text: size, overlap, stable chunk IDs
│       │   └── indexer.py    # clean, embed in batches, write to the store
│       ├── retrieval/
│       │   ├── __init__.py
│       │   ├── search.py     # embed query, query the store, apply TOP_K and relevance threshold
│       │   ├── format.py     # render hits as capped, cleaned observation text with source references
│       │   └── citations.py  # build citations only from hits retrieved in this run
│       └── tools/
│           ├── __init__.py   # build_default_registry(settings, embedder, store, *, budget=None, citations=None) -> ToolRegistry
│           ├── registry.py   # ToolRegistry, ToolFunction, jsonschema validation
│           └── search_documents.py  # build_search_documents_tool: schema + handler, MAX_SEARCHES accounting
├── tests/
│   ├── __init__.py
│   ├── conftest.py           # shared tmp_path corpus + index fixtures with sample documents
│   ├── fakes.py              # FakeLLM, FakeEmbedder, run_scripted, response builders, assert_history_valid
│   ├── helpers.py            # build_echo_registry, sample-document builders (including a corrupt PDF)
│   ├── test_agent_*.py       # core loop, dispatch, guards, truncation, prompt, end-to-end scenarios
│   ├── test_cli.py
│   ├── test_config.py
│   ├── test_errors.py
│   ├── test_llm_client.py
│   ├── test_embeddings.py
│   ├── test_store.py
│   ├── test_discover.py
│   ├── test_loaders.py
│   ├── test_chunker.py
│   ├── test_indexer.py
│   ├── test_search.py
│   ├── test_citations.py
│   ├── test_search_documents.py
│   ├── test_registry.py
│   ├── test_logging.py
│   ├── test_logtext.py
│   ├── test_live_llm.py      # @pytest.mark.live smoke test, deselected by default
│   └── test_scenarios.py     # replays scenarios and checks heading/mapping consistency
├── README.md                 # setup, usage, how it works, known limits, lessons learned
├── pyproject.toml            # setuptools, ruff, strict mypy, pytest settings
├── requirements.txt          # pinned runtime dependencies
├── requirements-dev.txt      # pinned pytest, ruff, mypy, stubs
├── .env.example              # placeholder LLM_API_KEY, MODEL_NAME, EMBEDDING_MODEL, CORPUS_DIR, INDEX_DIR, optional limits
├── .env                      # real keys (git-ignored)
└── .gitignore
```

Items marked "(planned)" and the module list above are a starting point. Add a module only when a feature needs it.

---

## 3. Module Responsibilities

| Module | Responsibility | May import | Must not import |
|---|---|---|---|
| `cli.py` | Parse CLI args, configure logging on `stderr`, check the index is usable at startup, wire `Settings`, `ToolRegistry`, `LLMClient`, `EmbeddingClient`, `VectorStore` and `Agent`, run single or interactive mode, map errors to exit codes | `agent`, `llm`, `embeddings`, `store`, `tools` (`build_default_registry`), `config`, `errors` | `ingest`, individual tool modules |
| `agent.py` | Keep immutable message `history`, expose `SYSTEM_PROMPT`, call the LLM, dispatch tool requests sequentially, enforce `max_iterations`, stop on a final answer, catch `ToolError` and truncate observations, log one line per step/call. Never forces or skips a search | `llm` (`LLMClient`), `logtext`, `models`, `tools.registry`, `errors` | `cli`, `config`, `ingest`, `store`, individual tool modules |
| `llm.py` | `LLMClient` protocol, the concrete provider client and `build_llm_client`: build requests, enforce timeout and 5 MB response cap, bounded retries, secret-safe error mapping | `httpx`, `models`, `config`, `errors` | `agent`, `tools`, `retrieval` |
| `embeddings.py` | `EmbeddingClient` protocol, the concrete embedder and `build_embedding_client`: embed batches of text with timeout, retries and secret-safe errors. The chosen embedder is local (`fastembed`, `BAAI/bge-small-en-v1.5`), so there is no network call and no API key | `fastembed`, `numpy`, `models`, `config`, `errors` | `agent`, `tools`, `retrieval`, `ingest` |
| `store.py` | `VectorStore` protocol and the concrete SQLite store (stdlib `sqlite3` + `numpy`, one `.db` file in `INDEX_DIR`): add chunks with vectors, query by vector (exact cosine), record and check embedding model name and chunking settings (`RetrievalIndexError` on mismatch) | `sqlite3`, `numpy`, `models`, `config`, `errors` | `agent`, `llm`, `tools` |
| `ingest/discover.py` | Walk the corpus root, keep supported file types, resolve each path and require `Path.is_relative_to(corpus_root)`, refuse links leaving the corpus | `config`, `errors`, stdlib | `agent`, `llm`, `tools`, `retrieval` |
| `ingest/loaders.py` | Extract text per file/page with size and page caps; skip corrupt, encrypted, scanned or empty files with a logged reason (`IngestError` per file) | `pypdf`, `models`, `errors`, `logtext` | `agent`, `llm`, `tools`, `retrieval` |
| `ingest/chunker.py` | `chunk_text`: split by `CHUNK_SIZE` with `CHUNK_OVERLAP`, no empty chunks, keep source/page, stable unique chunk IDs | `models`, stdlib | everything else in the package |
| `ingest/indexer.py` | Clean chunk text, embed in bounded batches, write to the store, return an `IngestReport` (indexed, skipped, why) | `embeddings`, `store`, `text`, `models`, `errors`, `logtext` | `agent`, `llm`, `tools`, `retrieval` |
| `retrieval/search.py` | Embed the query, query the store, apply `TOP_K` and the relevance threshold, return `SearchHit` objects | `embeddings`, `store`, `models`, `errors` | `agent`, `llm`, `ingest` |
| `retrieval/format.py` | Render hits as cleaned, capped text with corpus-relative source and page/chunk reference and a truncation marker | `models`, `text`, `logtext` | `agent`, `llm`, `ingest`, `tools` |
| `retrieval/citations.py` | Build `Citation` objects only from hits retrieved in this run | `models` | everything else in the package |
| `logtext.py` | `safe_log_text`: sanitize untrusted strings (queries, document names) for single-line, bounded logging | stdlib | `agent`, `llm`, `tools`, `cli` |
| `models.py` | Shared data types (`Message`, `ToolRequest`, `ToolResult`, `ToolSchema`, `LLMResponse`, `Chunk`, `SearchHit`, `Citation`) | stdlib | everything else in the package |
| `tools/registry.py` | `ToolRegistry` and `ToolFunction`: store schemas/handlers, look up by name, validate arguments with `jsonschema.Draft202012Validator`, convert failures to `ToolError` subclasses | `jsonschema`, `models`, `errors` | `agent`, `llm`, individual tool modules |
| `tools/__init__.py` | `build_default_registry(settings, embedder, store, *, budget=None, citations=None) -> ToolRegistry` (registers only `search_documents`) | `tools.registry`, `tools.search_documents`, `retrieval.citations`, `config` (`embeddings`, `store` typing-only) | `agent`, `llm`, `ingest`, `scripts` |
| `tools/search_documents.py` | `build_search_documents_tool`: JSON schema, handler that calls `retrieval`, counts searches against `MAX_SEARCHES`, returns no-hit as a normal observation | `models`, `errors`, `retrieval`, `text`, `tools.registry` (`ToolFunction`) | `agent`, `llm`, `ingest`, `config` |
| `text.py` | `clean_text`: drop control and invisible characters, collapse whitespace, cap length with truncation marker. Top-level so `ingest`, `retrieval` and `tools` can all import it without an import cycle through `tools/__init__.py` | stdlib | nothing else in the package (it must stay importable by every module) |
| `config.py` | Load `.env` via `dotenv_values`, expose immutable `Settings` (API keys with `repr=False`) and defaults (`MAX_ITERATIONS=10`, `MAX_OBSERVATION_CHARS=8000`, LLM/embedding timeout `30.0` s, retries `2`, plus `MAX_SEARCHES`, `TOP_K`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `MAX_CHUNK_CHARS` once chosen); validate `CORPUS_DIR` and `INDEX_DIR` | stdlib, `python-dotenv`, `errors` | everything else in the package |
| `errors.py` | Exception hierarchy (`RagError`, `ToolError`, `UnknownToolError`, `InvalidArgumentsError`, `ToolExecutionError`, `LLMError`, `APIError`, `RateLimitError`, `LLMTimeoutError`, `EmbeddingError`, `IngestError`, `RetrievalIndexError`, `MaxIterationsError`, `ConfigError`) | nothing | everything else in the package |

---

## 4. Data Flow

### 4.1 Ingestion (before the agent runs)

```mermaid
sequenceDiagram
    autonumber
    participant S as scripts/ingest.py
    participant D as discover.py
    participant L as loaders.py
    participant C as chunker.py
    participant I as indexer.py
    participant E as EmbeddingClient
    participant V as VectorStore (INDEX_DIR)

    S->>D: discover(corpus_root)
    D-->>S: supported files, all inside the corpus root
    loop each file
        S->>L: load(file)
        alt corrupt, encrypted, empty or too large
            L-->>S: IngestError (logged, file skipped)
        else text extracted
            L-->>C: pages of text
            C-->>I: chunks (source, page, stable ID)
            I->>E: embed(chunk batches)
            E-->>I: vectors
            I->>V: add(chunks, vectors)
        end
    end
    S->>V: record embedder name + chunking settings
    S-->>S: print IngestReport (indexed, skipped, why)
```

### 4.2 Answering a question (agentic retrieval)

```mermaid
sequenceDiagram
    autonumber
    participant U as User (cli.py)
    participant A as Agent loop (agent.py)
    participant L as LLMClient (llm.py)
    participant R as Registry (tools/)
    participant T as search_documents
    participant Q as retrieval/ + store

    U->>A: run("What did I decide about the Q3 budget?")
    A->>A: append user message to history
    loop until final answer or MAX_ITERATIONS
        A->>L: send(history, tool schemas)
        L-->>A: reply (text and/or tool requests)
        alt reply has a search request
            A->>A: append assistant turn
            A->>R: execute("search_documents", {query})
            R->>R: validate arguments against schema, check MAX_SEARCHES
            R->>T: call tool
            T->>Q: embed query, rank chunks (TOP_K)
            Q-->>T: hits (source, page, score, text)
            T-->>R: cleaned, capped text, or "No relevant passages found."
            R-->>A: observation (errors and empty results become text)
            A->>A: truncate, append tool result (matching id)
            Note over A,L: model judges relevance, then answers or<br/>rewrites the query and searches again
        else reply is a final answer
            A-->>U: answer text with citations (or "not in the documents")
        end
    end
    Note over A,U: MAX_ITERATIONS reached -> MaxIterationsError
```

A search that finds nothing, or an index problem, is not a crash. The tool returns a normal observation (or the registry turns the error into one), and the model can rewrite the query or tell the user.

---

## 5. File Naming & Placement Rules

- Modules, packages and test files: `snake_case.py`. Classes: `PascalCase`. Functions and variables: `snake_case`. Constants: `UPPER_SNAKE_CASE`.
- Tests mirror source: `src/agentic_rag/ingest/chunker.py` is tested by `tests/test_chunker.py`.
- Each tool lives in its own file under `tools/` and exposes its JSON schema next to its function.
- Constants such as model names, `MAX_ITERATIONS`, `MAX_SEARCHES`, `TOP_K`, chunking settings, size caps and timeouts live in `config.py`, never inline. The corpus and index roots come from `CORPUS_DIR` and `INDEX_DIR` in `.env`, never hard-coded.
- Tests build their corpus and index with pytest's `tmp_path`. They never touch the real `data/` folder or any of the user's own documents.
- New feature specs go in `context/specs/<feature-name>.md`. Research output goes in `docs/` or `context/specs/`.
- Scenarios live in `docs/scenarios.md`; saved runs go in `docs/transcripts/<scenario-slug>.md`.
- Never commit `.env`, `.venv/`, `data/` contents (corpus or index), caches, or `graphify-out/`.

---

## 6. Updating This Document

When a feature adds, moves or removes a module, update sections 2 and 3 in the same commit, and mark it in `context/current-feature.md`.

Open decisions from `project-overview.md` that will change this file once settled:
- **Which documents form the corpus**: affects `ingest/loaders.py` (supported file types) and the sample data in `data/corpus/`.
- **Embedding model and vector store**: **Resolved** on 2026-12-21 (local `fastembed`, `sqlite3` + `numpy` single `.db` index file, `pypdf`; see `docs/retrieval-decisions.md`). Reversing any of them changes `embeddings.py`, `store.py` or `ingest/loaders.py`, `requirements.txt`, and needs an index rebuild.
- **Chunk size, overlap and default `TOP_K`**: the limits in `config.py` and `ingest/chunker.py`.
- **How the relevance self-check works**: **Resolved** on 2026-12-22 (in-loop self-check by the main model; no `retrieval/grade.py` module added; prompt requirements recorded in `docs/retrieval-decisions.md`).
- **Which LLM provider and model**: affects `llm.py`, `.env.example` and `docs/llm-provider.md`.
- **The basic-vs-agentic comparison question set**: affects `scripts/compare_basic_vs_agentic.py` and `docs/scenarios.md`.
