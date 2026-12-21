# 08. Embedding Client

- **Roadmap source**: `spec-roadmap.md`, Sprint 2 > Task 2.4 (subtasks 2.4.1 to 2.4.4)
- **Branch**: `feature/embedding-client`
- **Estimate**: 7 h
- **Status**: In progress (code and tests done, awaiting review)
- **Decision applied (2026-12-21)**: spec 05 chose the local `fastembed` model, so requirements 6 to 9 (hosted) are dropped and 10 to 11 (local) apply. No `httpx`, API key, retries or response cap. In requirements 5 and 12, "embedding API" reads "embedding model"; messages are `could not load the embedding model`, `the embedding model failed`, `malformed reply from the embedding model`, `embedding size changed`. `build_embedding_client(settings, *, cache_dir=None)` has no `http_client`; `cache_dir` defaults to `data/model-cache`. `EMBEDDING_BATCH_SIZE = 32`.

## 1. Overview

A thin wrapper around the chosen embedding model, hidden behind a small `EmbeddingClient` protocol. Ingestion (spec 10) and search (spec 12) depend only on the protocol, so tests use `FakeEmbedder` and the model can be replaced.

Business value: isolates the part of the system that turns text into vectors, with batching, timeouts, bounded retries and error mapping, so the rest of the code never sees provider shapes, raw HTTP errors, or document text in an error message.

Relation to the roadmap: fourth task of Sprint 2. Used by specs 09 (metadata), 10 (indexing), 12 (query embedding) and 22 (CLI wiring). It cannot be finished before spec 05 chooses the embedder.

## 2. Goals and Non-Goals

**Goals**
- A protocol that returns one vector per input text, in order, all of the same size.
- The concrete embedder chosen in spec 05, with bounded batches, timeout, bounded retries and a response size cap (or no network at all for a local model).
- Every failure mapped to `EmbeddingError` with a secret-safe message.

**Non-goals**
- Choosing the embedder (spec 05) or the LLM provider (spec 15).
- Storing or searching vectors (spec 09), chunking (spec 07).
- Caching embeddings, streaming, or using more than one embedder at once.

## 3. Functional Requirements

**Decision-dependent**
1. Exactly one of requirements 6 to 9 (hosted) or 10 to 11 (local) applies, according to spec 05. The other block is dropped when the decision is recorded; nothing else changes.

**Protocol and factory**
2. `embeddings.py` defines `class EmbeddingClient(Protocol)` with `model_name: str`, `dimension: int` (read-only) and `embed(self, texts: Sequence[str]) -> list[list[float]]`. `embed` returns exactly one vector per text, in the same order, and every vector has `dimension` floats. An empty input list returns `[]` without any call.
3. `build_embedding_client(settings: Settings, http_client: httpx.Client | None = None) -> EmbeddingClient` returns the real client. Passing an `httpx.Client` lets tests inject `httpx.MockTransport` (hosted case; `httpx` is assumed, see section 10).
4. `embed` raises `ValueError` if any text is empty or whitespace-only, so providers cannot disagree about empty input. (`FakeEmbedder` returns a zero vector for it, spec 03; the real client is stricter.)
5. `dimension` is the vector size of the model. It is taken from the first successful reply and cached; reading it before any call makes exactly one probe call with a short fixed text (assumed, see section 10). If a later reply has a different size, `EmbeddingError("embedding size changed")` is raised.

**Hosted embedder**
6. The input is split into batches of at most `EMBEDDING_BATCH_SIZE` texts, a module constant in `config.py` (not an environment setting) chosen from the provider limit recorded in spec 05. Batches are sent one after another and the vectors are joined in input order.
7. Each request uses a timeout of `settings.embedding_timeout_seconds` (connect, read, write and pool). The API key is `settings.embedding_api_key`, or `settings.llm_api_key` when it is `None` (inferred).
8. Retry only for timeouts, HTTP 429 and HTTP 5xx, up to `settings.embedding_max_retries` extra attempts. The wait before retry n is `min(2 ** (n - 1), 10)` seconds, or the `Retry-After` header in seconds when present, capped at 10. The sleep function is injectable (`sleep: Callable[[float], None] = time.sleep`) so tests do not wait. After the last failure the last mapped error is raised.
9. The response body is size-checked against `settings.max_response_bytes` before parsing. The parser accepts vectors in any order when the provider labels them with an index (and re-orders them), requires exactly one vector per input text, requires every number to be a finite float, and requires all vectors in the reply to have the same length. Anything else is `EmbeddingError("malformed reply from the embedding API")`.

**Local embedder (alternative to 6 to 9)**
10. The model is loaded once, on first use, and reused. After setup no network call is made at embed time. A model that cannot be loaded raises `EmbeddingError("could not load the embedding model")` with the cause chained.
11. Texts are processed in batches of at most `EMBEDDING_BATCH_SIZE`; any failure inside the model is mapped to `EmbeddingError("the embedding model failed")`.

**Errors, logging and fakes**
12. Every failure is an `EmbeddingError` with fixed wording: `"the embedding API timed out"`, `"the embedding API rate limit was reached"`, `"authentication failed"` (401 and 403), `"the embedding API returned HTTP {status}"`, `"could not reach the embedding API"`, `"malformed reply from the embedding API"`, `"the embedding API rejected the input"` (other 4xx).
13. Error messages and log records never contain the API key, request headers, the request body (it is document text), the response body, or the URL query string.
14. The client logs one `DEBUG` line per attempt (attempt number, batch size, status or error class, duration) and one `WARNING` per retry. It never logs the input texts.
15. `FakeEmbedder` (spec 03) satisfies the protocol; a test module assigns it to a variable annotated `EmbeddingClient` so `mypy` verifies this.
16. `tests/test_embeddings.py` uses a mock transport (or a stub model for the local case) and covers: one text; many texts split across batches with the order preserved; a reply with out-of-order indexes; a count mismatch; vectors of different lengths; a non-finite number; an empty input list (no call); empty and whitespace-only text (`ValueError`); 401; 429 then success with `Retry-After` honored and capped at 10; 500 then success; timeout then success; retries exhausted; malformed JSON; a body over the size cap; a size change between replies; and that no key, header or document text appears in any exception message or log record.

## 4. Non-Functional Requirements

- **Security**: the API key lives only in `Settings` (excluded from `repr`) and in the one request header; never in logs, messages, tests or fixtures (tests use the fake key `test-key`).
- **Privacy**: with a hosted embedder, document text is sent to the provider. The README states this (spec 28).
- **Reliability**: the worst-case time for one batch is bounded: `(embedding_max_retries + 1) * embedding_timeout_seconds + total backoff`.
- **Boundedness**: batch size and response size are capped; one call never sends or accepts an unbounded payload.
- **Determinism**: for a fixed model the same text gives the same vector (tests use the fake; real outputs may vary slightly by provider).
- **Typing**: `mypy --strict` passes; provider JSON is parsed into typed structures at the boundary.

## 5. User Stories

**US-1: Embed a batch**
- Given a mocked provider and 5 texts
- When `embed` runs
- Then it returns 5 vectors in the same order, each of the same size.

**US-2: Large input is split**
- Given more texts than `EMBEDDING_BATCH_SIZE`
- When `embed` runs
- Then the provider receives several requests and the joined result keeps the input order.

**US-3: Rate limited**
- Given the provider answers 429 once and then succeeds
- When `embed` runs
- Then it waits per `Retry-After` (at most 10 seconds), retries once and returns the vectors.

**US-4: Key and text never leak**
- Given a 401 response
- When `embed` raises
- Then the message is `authentication failed` and contains neither the key nor any document text.

## 6. Dependencies

- Specs 02 (`EmbeddingError`, `Settings`) and 03 (`FakeEmbedder`). Spec 05 (the embedder decision, the provider batch and input limits).
- External: the chosen embedding provider's HTTP API, or the chosen local model files.
- Library: `httpx` (assumed for the hosted case) or the local model package, pinned in `requirements.txt` by spec 05.

## 7. Data Model and Key Entities

Provider request and reply shapes are internal to `embeddings.py` and documented in `docs/retrieval-decisions.md` (spec 05). Public entities: the protocol above and the constant `EMBEDDING_BATCH_SIZE`.

## 8. Interface Contracts

```python
class EmbeddingClient(Protocol):
    model_name: str
    @property
    def dimension(self) -> int: ...
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...

def build_embedding_client(settings: Settings, http_client: httpx.Client | None = None) -> EmbeddingClient: ...
```

Raises: `EmbeddingError` (all failures), `ValueError` (empty text).

## 9. Edge Cases and Error Handling

- **Text longer than the model's input limit**: the provider rejects it or truncates it. Chunks are bounded by `CHUNK_SIZE` and queries by the tool schema (spec 13), and spec 05 checks that `CHUNK_SIZE` fits the limit. A rejection maps to `"the embedding API rejected the input"`.
- **A reply with fewer or more vectors than inputs**: malformed; never padded or truncated silently.
- **`Retry-After` as an HTTP date**: ignored, default backoff used.
- **A 4xx other than 401, 403 and 429**: not retried, mapped with the fixed message, no status text from the body.
- **DNS or TLS failure**: `"could not reach the embedding API"`.
- **Model changed since the index was built**: not detected here; the vector size check (requirement 5) catches a size change, and spec 09 compares the model name.
- **No real waiting in the default suite**: sleep and clock are injectable.

## 10. Open Questions and Assumptions

- **Open (blocking, roadmap open question 2)**: which embedder, local or hosted. Spec 05 records the choice and decides which block of requirements stays.
- **Assumption**: direct HTTP with `httpx` for a hosted provider, so tests can use `httpx.MockTransport` as the project standards require, as in project 03's LLM client. If the provider's SDK is preferred, the test approach changes.
- **Assumption**: `dimension` is learned from the first reply, with one probe call if it is read earlier. An alternative is a fixed table of model sizes, or a `EMBEDDING_DIMENSION` setting; either would change spec 02.
- **Assumption**: `EMBEDDING_BATCH_SIZE` is a module constant added to `config.py` by this spec. Spec 02 has no batch size setting, so spec 02 gains one constant when this is implemented.
- **Assumption**: when `EMBEDDING_API_KEY` is not set, the LLM key is reused. Spec 05 may make the separate key required.
- **Risk, for spec 12 and spec 10 (found in review, 2026-12-21)**: the first `embed` call loads the model and, if the cache is empty, downloads about 63 MB and creates `data/model-cache`. If that first call is a search, the agent path would download and write files, against "ingestion is separate" and "no network at embed time". Decide there: ingest warms the cache and the CLI checks for it, or the client gets an opt-in no-download mode (whether `fastembed` supports `local_files_only` is unverified).
- **Risk, for docs (spec 28)**: the model download has no timeout or retry owned by this module (it relies on the download library). `embedding_timeout_seconds`, `embedding_max_retries` and `max_response_bytes` are unused by the local client; consider removing them from spec 02 later.
- **Rule for specs 10, 12 and 22**: the `__cause__` of an `EmbeddingError` is not sanitized (it can hold the cache path, a URL or batch text). Never log it with `logger.exception` or `exc_info=True` to a model-visible or shared sink. Spec 22 should pass `cache_dir` to `build_embedding_client` explicitly, because the default needs `pyproject.toml` and raises `ConfigError` without it.
- **Assumption**: the protocol names (`model_name`, `dimension`) match the `FakeEmbedder` in spec 03, which marked them provisional. If they change here, spec 03 changes.

## 11. Milestones

1. **M1** (1.5 h): protocol, `build_embedding_client`, `dimension` rule (2.4.1).
2. **M2** (2.5 h): the concrete embedder with batching, timeout, retries and size cap (2.4.2).
3. **M3** (1.5 h): error mapping with secret-safe messages (2.4.3).
4. **M4** (1.5 h): `tests/test_embeddings.py` (2.4.4).
