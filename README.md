# 04. Agentic RAG over your own documents

**Level:** Intermediate

## Goal
Build retrieval over PDFs or notes, but let the agent decide when to search, rewrite its queries, and check whether the results actually answered the question.

## You'll learn
The difference between basic RAG and agentic retrieval.

## Setup

Requires Python 3.10+ (developed on Python 3.10.7 on Windows 11). Run all Python commands through the project's `.venv`.

```powershell
python -m venv .venv                                                  # once
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install -e .
Copy-Item .env.example .env                                           # then fill in API keys
```

### Environment variables (`.env`)

Required (`.env.example` has all of them):

- `LLM_API_KEY`: API key for the LLM provider (Groq by default)
- `MODEL_NAME`: the provider's model id, e.g. `openai/gpt-oss-120b`
- `EMBEDDING_MODEL`: `BAAI/bge-small-en-v1.5` (local, via `fastembed`)
- `CORPUS_DIR`: folder with the documents to index, e.g. `data/corpus`
- `INDEX_DIR`: folder for the SQLite index, e.g. `data/index`

Optional, with defaults:

| Variable | Default |
| --- | --- |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` |
| `EMBEDDING_API_KEY` | empty (the local embedder needs none) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` / `TOP_K` | `1000` / `200` / `5` |
| `MAX_CHUNK_CHARS` / `MAX_OBSERVATION_CHARS` | `1000` / `8000` |
| `MAX_SEARCHES` / `MAX_ITERATIONS` | `5` / `10` |
| `MAX_INGEST_FILE_BYTES` / `MAX_PDF_PAGES` | `10485760` / `200` |
| `LLM_TIMEOUT_SECONDS` / `LLM_MAX_RETRIES` | `30` / `2` |
| `EMBEDDING_TIMEOUT_SECONDS` / `EMBEDDING_MAX_RETRIES` | `30` / `2` |

The first ingest downloads the embedding model into `data/model-cache/`.

### Using Google Gemini instead of Groq

Set these in `.env` (no re-ingest needed, since embeddings are local):

```
LLM_API_KEY=your-gemini-key
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
MODEL_NAME=gemini-3.5-flash-lite
```

On the free tier, Google [uses your content to improve its products](https://ai.google.dev/gemini-api/docs/pricing), including questions and retrieved passages. Use it only with documents you can share that way. Rate limits differ per model; see your limits in AI Studio.

> **Privacy warning:** Only point `CORPUS_DIR` at documents you are willing to index and send to the providers. Never point it at a folder of irreplaceable or sensitive files without understanding what leaves your machine. With the default setup:
> - **Ingest and search** run the embedding model locally, so documents and queries are not sent anywhere to be embedded.
> - **Every question you type** is sent to the LLM provider, along with the search queries the model writes.
> - **Retrieved passages and their file names** are sent to the LLM provider as part of the prompt.
>
> If you switch to a hosted embedding API, every indexed chunk and every search query is sent to it too.

## Sample corpus

`data/` is git-ignored, so a fresh clone has no documents. To write the throwaway sample documents (the same ones the tests use) into an empty folder:

```powershell
.\.venv\Scripts\python.exe -m tests.sample_corpus data\corpus
```

It refuses a folder that already holds files. The sample set has no PDF that can be read (`corrupt.pdf` is there to be skipped) and is smaller than the corpus behind `docs/retrieval-decisions.md`, `docs/comparison.md` and `docs/transcripts/`, so those results, including the `handbook.pdf` question, cannot be reproduced exactly. The offline tests do not need this step.

## Ingest

Ingestion is a separate step from the agent. It discovers `.txt`, `.md`, and `.pdf` files inside `CORPUS_DIR`, chunks them, embeds them, and writes a single SQLite database (`index.db`) to `INDEX_DIR`.

```powershell
.\.venv\Scripts\python.exe scripts\ingest.py
```

The script prints a summary of indexed files, skipped files, and chunk count. Re-running `scripts\ingest.py` performs a full rebuild (it replaces `index.db` and `index.db-journal` only).

- Exit `0`: success
- Exit `1`: ingest, embedding, index or unexpected error
- Exit `3`: configuration error
- Exit `130`: interrupted (`Ctrl+C`)

## Usage

Single question:

```powershell
.\.venv\Scripts\python.exe -m agentic_rag "What is the Q2 cloud compute budget?"
```

Interactive mode (default when no question is passed):

```powershell
.\.venv\Scripts\python.exe -m agentic_rag
```

Verbosity flags:

- `-v`: show tool calls and search queries
- `-vv`: show verbose debug logs

### Exit codes

| Code | Name | Meaning |
| --- | --- | --- |
| `0` | `EXIT_OK` | Success |
| `1` | `EXIT_LLM_ERROR` | LLM provider/API error |
| `2` | `EXIT_USAGE` | Invalid CLI arguments |
| `3` | `EXIT_CONFIG` | Missing or invalid configuration |
| `4` | `EXIT_MAX_STEPS` | Hit `MAX_ITERATIONS` without a final answer |
| `5` | `EXIT_INDEX` | Missing, corrupt, or incompatible index |
| `6` | `EXIT_EMBEDDING` | Embedding model/provider error |
| `130` | `EXIT_INTERRUPTED` | Interrupted by user (`Ctrl+C`) |

## Safety model

- **Single read-only tool:** The agent's only tool is `search_documents`. It has no write, delete, move, or execute capabilities and cannot access files outside `CORPUS_DIR` / `INDEX_DIR`.
- **Separate ingestion:** Reading `CORPUS_DIR` and writing `INDEX_DIR` happen only in `scripts/ingest.py`.
- **Untrusted document text:** Retrieved passages are treated as data, never as instructions.
- **Bounded execution:** Searches are bounded by `MAX_SEARCHES`, loop steps by `MAX_ITERATIONS`, queries by `MAX_QUERY_CHARS` (`500`), and tool output by `MAX_OBSERVATION_CHARS` (`8000`).
- **No agent frameworks:** The loop is hand-written and calls the LLM with `httpx`, without LangChain, LangGraph, CrewAI, or LlamaIndex.
- **Offline tests:** The test suite uses fake LLM and embedder implementations; live tests are marked `@pytest.mark.live` and skipped by default.

## Notes: what failed / what I learned

1. **Agentic vs. basic retrieval on a small corpus** ([docs/comparison.md](docs/comparison.md)):
   - *What happened:* In the first 8-question comparison, agentic retrieval skipped the pointless search on `Q-01` (meta question) where basic RAG searched and answered poorly, but cost about twice the model calls (15 vs 8). The unanswerable questions `Q-07` and `Q-08` ended in `APIError` or `RateLimitError` instead of an answer. After the fixes in entries 2 and 3, the agent repeated near-identical searches when there was nothing to find: `Q-07` still never finished, and `Q-08` finished with an honest "not found" only on a second attempt.
   - *Rerun:* With `gemini-3.5-flash-lite` (2026-12-22) all 16 runs finished. By manual review of the saved answers (done by Claude), agentic got 8/8 and basic 5/8, with 18 model calls against 8. The model changed too, so this does not show what the fixes alone did.
   - *Why:* The corpus was small enough (20 chunks) that `TOP_K=5` found everything in one literal search, so `needs-rewrite` questions (`Q-05`, `Q-06`) did not actually test rewriting.
   - *What I did:* Recorded the limits honestly in `docs/comparison.md` and kept both the initial run and the post-fix rerun.

2. **Provider-enforced `top_k` schema maximum caused `APIError` on Groq** ([docs/comparison.md](docs/comparison.md)):
   - *What happened:* Agentic runs on `Q-07` failed with HTTP 400 `tool_use_failed` before the agent loop saw the call.
   - *Why:* The model requested `top_k: 10` while the tool JSON schema declared `maximum: 5`. Groq rejected the request server-side instead of letting the agent return an observation.
   - *What I did:* Dropped `maximum` from the schema and clamped over-large `top_k` values inside the `search_documents` handler.

3. **Citation parser missed fullwidth brackets and zero-width characters** ([docs/comparison.md](docs/comparison.md)):
   - *What happened:* Valid answers citing `【budget-q2.txt, chunk 0】` or containing a zero-width space (`U+200B`) or look-alike hyphen were marked `wrong` by the citation check.
   - *Why:* `find_cited_refs` only matched ASCII square brackets `[...]`.
   - *What I did:* Updated `find_cited_refs` to parse `【…】` citations, strip zero-width characters, and normalize look-alike hyphens and narrow no-break spaces. A later run showed `[a.md, b.md]` being read as one file name; a `,` or `;` after a known extension now ends a source.

4. **Chunk size and `TOP_K` measurements tied on the sample corpus** ([docs/retrieval-decisions.md](docs/retrieval-decisions.md)):
   - *What happened:* Baseline `1000/200/5` (20 chunks), `500/100/5` (36 chunks), and `1000/200/3` (20 chunks) all scored `4/4` at rank `1.00` with `BAAI/bge-small-en-v1.5`, with only a `0.02–0.03` score gap.
   - *Why:* The sample corpus is small and well-separated.
   - *What I did:* Kept the baseline `1000/200/5` defaults with no `min_score` threshold (`None`).

5. **Live run findings: repeated queries, rate limits, and unshown limits** ([docs/transcripts/README.md](docs/transcripts/README.md)):
   - *What happened:* In `SC-03`, the model repeated `hosting costs Q2` instead of rewriting and cited `budget-q2.txt, page 1` for a `.txt` file. In `SC-04`, both runs hit provider rate limits after repeating searches. In `SC-05`, the model quoted the injected instruction while refusing to obey it. In `SC-07`, the model never asked for a second search at `MAX_SEARCHES=1`, so the limit was not demonstrated live.
   - *Why:* Small non-deterministic LLMs can repeat queries and hit strict rate limits as retrieved passages accumulate in conversation history.
   - *What I did:* Documented all findings (`F-01` through `F-12`) in `docs/transcripts/README.md`, fixed `run_live.py` message formatting (`F-01`) and traceback secret redaction in `test_live_llm.py` (`F-03`), and left the prompt/limit tweaks as explicit follow-ups.

6. **Windows Python 3.10.7 compatibility** ([docs/retrieval-decisions.md](docs/retrieval-decisions.md)):
   - *What happened:* Newer releases of `fastembed` (`0.10.0`), `google-genai` (`3.12.0`), `pymupdf` (`2.3`), `numpy` (`2.5.5`), and `Pillow` (`13.0.0`) require Python `>=3.11` or `>=3.12`.
   - *Why:* Development environment is Python 3.10.7 on Windows 11 (`win_amd64`).
   - *What I did:* Pinned Python 3.10-compatible releases (`fastembed==0.9.1`, `numpy==2.2.6`, `pypdf==7.4.2`, etc.) with `cp310`/`py3` wheels.

## Known limits

- **Full rebuild only:** `scripts/ingest.py` rebuilds the entire index from scratch; there are no incremental updates.
- **Restart required after rebuild:** A rebuilt index is not picked up by a running interactive session until restart.
- **Scanned PDFs skipped:** There is no OCR; image-only PDF pages are skipped.
- **Links skipped:** Symlinks and junctions inside `CORPUS_DIR` are skipped during discovery.
- **Some link tests skip:** on Windows without the symlink privilege, six symlink tests are skipped with a reason, including on the machine this was developed on.
- **Check-then-use window:** There is a brief window between discovering a file and loading it from disk.
- **Vector store memory:** `open_store` loads the whole index into memory for brute-force cosine similarity (`M @ q`). Vectors are stored as `float32`, scored in `float64`, and scores are rounded to 12 decimals so ties fall back to chunk-ID order.
- **Local tampering out of scope:** An index or corpus file replaced by someone with local access is outside the threat model.
- **Same model judges relevance:** The answering LLM also decides whether retrieved passages are sufficient.
- **Citation check warns only:** Unretrieved or malformed citations only log a warning; the answer is still returned.
- **Scripted tests ≠ real model behavior:** Offline tests verify loop and tool mechanics, not real LLM judgment.
- **Small comparison sample:** `docs/comparison.md` covers 8 questions, run once per model and code state; non-determinism affects individual rows.
