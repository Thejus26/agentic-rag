# Project Overview: 04. Agentic RAG over your own documents

- **Level:** Intermediate
- **Status:** Not started
- **Part of:** Agentic AI Learning Projects (see `../../README.md`)

## Purpose
Understand the difference between basic RAG (always retrieve once, then answer) and agentic retrieval (the agent controls retrieval): deciding when to search, rewriting queries that did not work, and checking whether the results actually answered the question.

## Goal
Build retrieval over your own PDFs or notes, where the agent decides:
- **when** to search (and when it does not need to),
- how to **rewrite** its queries, and
- whether the results actually **answered** the question (and retry if not).

For example: "What did I decide about the Q3 budget?" The agent searches, sees that the hits are about Q2, rewrites the query with different terms, searches again, then answers with citations, or says plainly that the documents do not contain the answer.

## What you'll learn
- The difference between basic RAG and agentic retrieval
- Ingesting documents: load, chunk, embed and index
- Exposing retrieval to an agent as a tool it can call zero, one or many times
- Query rewriting and a self-check on result relevance
- Grounding answers in retrieved text and citing the source
- Treating retrieved document text as untrusted data, not instructions
- Handling retrieval failures (no hits, weak hits, unreadable file, index built with a different embedder) gracefully

## Scope
**In scope**
- Document ingestion: load, chunk, embed and index PDFs/notes from a single corpus folder (a separate step that runs before the agent)
- A `search_documents` tool the agent can call zero or more times, returning ranked chunks with their source and page/chunk reference
- Query rewriting and a self-check on result relevance, with a bounded number of searches per question
- Answers that cite their source documents/chunks, and an honest "not found in the documents" when nothing relevant is retrieved
- Caps on how much retrieved text is passed back to the model (top-k, characters per chunk, total observation size)
- Graceful handling of failed calls (empty index, no hits, corrupt or encrypted PDF during ingestion, embedding/LLM API errors)
- A comparison of basic RAG (single retrieval, no rewrite) against agentic RAG on a few test questions

**Out of scope**
- Long-term personal memory (project 05), multi-agent pipelines
- Giving the agent any write, delete, move or execute capability, or access outside the corpus folder
- Agent frameworks (LangGraph, CrewAI, LangChain, LlamaIndex, etc.)

## Stack
Retrieval stack decided on 2026-12-21 (reasons, risks and "revisit when" lines in `docs/retrieval-decisions.md`); the LLM provider is still open (see open questions):
- Python 3.10+, hand-written tool-calling loop in `src/agentic_rag/` (no agent framework), reusing the loop from projects 01 and 02
- Embedding model: local `fastembed==0.9.1` with `BAAI/bge-small-en-v1.5` (384-d, ONNX on CPU). Document text never leaves the machine and no `EMBEDDING_API_KEY` is needed
- Vector store: stdlib `sqlite3` + `numpy==2.2.6`, one `.db` file in `INDEX_DIR` holding chunks, vectors and the index manifest (embedding model, vector size, chunking settings)
- PDF text extractor: `pypdf==7.4.2`
- Tool argument validation: `jsonschema==4.26.0` (over pydantic, because tool schemas are already JSON schemas sent to the model)
- Runtime dependencies in `requirements.txt` and dev dependencies in `requirements-dev.txt`, with pinned versions added only when a feature needs them (`pytest`, `ruff`, `mypy`, `jsonschema`, `python-dotenv`, `httpx` are the likely baseline, as in earlier projects)
- A small, git-ignored `data/` corpus for manual and live runs; pytest `tmp_path` corpora and indexes (with a fake embedder) for offline tests

## Deliverables
- Ingestion pipeline and agentic retrieval loop
- A small set of test scenarios, including: a question that needs no search, a question answered by one search, a question that needs a rewritten query, a question the documents cannot answer, and a document containing injected instructions, with the agent's behavior on each
- Comparison of basic RAG vs. agentic RAG on a few test questions (answer quality, citations, number of searches)
- Notes in `../README.md` on failures and lessons

## Depends on
`01-tool-calling-assistant` (core tool-calling loop) and `02-react-research-agent` (multi-step lookups, trace logging). It can also reuse the untrusted-content handling and error-as-observation ideas from `03-personal-file-assistant`.

## Open questions
- Which documents form the corpus?
- **Resolved**: Embedding model and vector store choice? Local `fastembed` + `BAAI/bge-small-en-v1.5`, `sqlite3` + `numpy`, `pypdf`. See `docs/retrieval-decisions.md`.
- **Provisional**: Chunk size and overlap, and the default `TOP_K`? Starting values are `CHUNK_SIZE=1000`, `CHUNK_OVERLAP=200`, `TOP_K=5` (see `docs/retrieval-decisions.md`); spec 25 fixes them by measurement.
- **Resolved**: How should the relevance self-check work? The main model judges inside the loop (no extra grading call). See `docs/retrieval-decisions.md` (`## Relevance check`).
- Which LLM provider and model for the agent loop?
- Which test questions and expected answers make the basic-vs-agentic comparison fair?
