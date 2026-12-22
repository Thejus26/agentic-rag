# LLM Provider: Groq (OpenAI-Compatible Chat Completions)

*Recorded: 2026-12-21. Claims about Groq's API (endpoints, models, limits, errors, headers) were
checked against the official Groq documentation on that date, and each carries its source. None of
the Groq pages shows its own publication or update date, so the date given is the date we read
them. Statements about how `httpx`, `httpcore` and `h11` behave are **not** from their official
documentation: they come from reading the library code and are marked "library behaviour". Claims
we could not confirm are marked **unverified**.*

## Provider and model

- **Provider:** Groq, through its OpenAI-compatible REST API.
- **Model:** set by `MODEL_NAME`; the `.env.example` placeholder is `openai/gpt-oss-120b`. The id
  contains a `/`; it is passed through unchanged as the request's `model` field.
- **Why this provider:** recorded here as chosen by the project owner. The alternatives that were
  weighed are not written down anywhere yet (open item: add them if the choice is ever revisited).
- **Base URL:** `LLM_BASE_URL` (default `https://api.groq.com/openai/v1`). `config.py` requires
  `https`, a host, no credentials, no query string or fragment, ASCII only, and no whitespace,
  control characters, backslash or empty port; a trailing `/` is stripped. The error never repeats
  the value. The API key and the prompt, which holds retrieved document text, are sent to this
  URL. The host and port must also survive a round trip through the parser (so
  `https://[::1]evil.example.com` is refused: `urllib` reads it as host `::1`, which is not what
  httpx would connect to). It does **not** check that the host is the one you meant: a typo in the
  host name still sends the key there. `http://localhost` servers are out of scope for now.
  `Settings` built by hand (as some tests do) skips this validation.
- **Bounds:** `LLM_MAX_RETRIES` at most 10 and `LLM_TIMEOUT_SECONDS` at most 600, so a typo cannot
  mean hours of retrying or an `OverflowError` from the socket layer.
- **Endpoint:** `POST {LLM_BASE_URL}/chat/completions`.
- Source: <https://console.groq.com/docs/openai> (base URL) and
  <https://console.groq.com/docs/api-reference> (chat path), read 2026-12-21.

## Authentication

- Header: `Authorization: Bearer <LLM_API_KEY>`, plus `Content-Type: application/json` and
  `Accept-Encoding: identity` (library behaviour: httpx decompresses each chunk before the size cap
  sees it, so the client asks for an uncompressed reply rather than risk a small compressed body
  expanding in memory; how far a body can expand is **unverified**).
- Redirects are never followed (`follow_redirects=False`), even with an injected client that would,
  because a redirect would resend the prompt body to another origin. Library behaviour: httpx still
  honours the `HTTP(S)_PROXY` environment variables (`trust_env`), so in an environment with a proxy
  the key and prompt go through it, and a malformed proxy variable can make building the client
  raise (**unverified**).
- The key is read only from `Settings.llm_api_key`. It never appears in logs, error messages or
  tests (tests use the fake key `test-key`).
- Source: the `curl` examples in <https://console.groq.com/docs/api-reference>, read 2026-12-21.
  (The OpenAI-compatibility page only says to pass the key as the SDK `api_key`.)

## Tool calling

- **Support:** the `openai/gpt-oss-120b` page lists "Tool Use" under capabilities.
  Source: <https://console.groq.com/docs/model/openai/gpt-oss-120b>, read 2026-12-21.
- **Parallel tool calls: conflicting documentation.** The tool-use table marks
  `openai/gpt-oss-120b` as "Parallel Tool Use Support? No", while the API reference says
  `parallel_tool_calls` "Defaults to true". The client does not depend on either: it accepts one or
  several tool calls in a reply. Sources: <https://console.groq.com/docs/tool-use/overview> and
  <https://console.groq.com/docs/api-reference>, read 2026-12-21.
- **Describing tools:** each `ToolSchema` goes into the top-level `tools` array as
  `{"type": "function", "function": {"name", "description", "parameters"}}`.
- **A tool request in a reply:** `choices[0].message.tool_calls` is a list of
  `{"id", "type": "function", "function": {"name", "arguments"}}`. `arguments` is a JSON **string**
  ("JSON string of arguments (needs parsing)").
- **Sending a tool result back:** a message `{"role": "tool", "tool_call_id": <id of the request>,
  "content": <string>}`. The docs example also carries a `name` field; this client omits it
  (the id is what matches the request) and has not needed it. **Unverified** whether Groq ever
  requires `name`; a live run (spec 27) will show.
- Source for the three points above: <https://console.groq.com/docs/tool-use/overview>, read
  2026-12-21.
- **Messages we send:** `system` (prepended when non-empty), `user`, `assistant` (`content` is `null`
  when empty and tool calls are present, plus `tool_calls`), and `tool`.
- **Replayed invalid arguments (unverified):** if the model sends `arguments` that are not valid
  JSON, the raw string is kept in `ToolRequest.arguments` (the registry then reports an
  `InvalidArgumentsError` observation) and is sent back unchanged in the next request's assistant
  turn. The docs do not say whether Groq validates replayed `arguments`. If it answers HTTP 400,
  the run ends with an `APIError`. To be settled by the live smoke test in spec 27; the fix would be
  to replay `"{}"` for such calls.

## Alternative provider: Google Gemini

*Added 2026-12-22.* Gemini's OpenAI-compatible endpoint
(`https://generativelanguage.googleapis.com/v1beta/openai`) works with the same client.

- **Thought signatures:** Gemini 3 and later attach
  `extra_content.google.thought_signature` to a tool call and answer HTTP 400 if it is not sent back
  with that call. The client keeps that one string (`ToolRequest.thought_signature`) and replays it
  unchanged. The rest of `extra_content` is dropped, and nothing is added for providers that send
  none. Source: <https://ai.google.dev/gemini-api/docs/generate-content/thought-signatures>.
- **Privacy:** free-tier content is used to improve Google's products
  (<https://ai.google.dev/gemini-api/docs/pricing>).
- **Live run (2026-12-22):** one question with `gemini-3.5-flash-lite` on the sample corpus searched
  once and answered with a citation; the request carrying the tool result was accepted.

## Reply handling in this client

- Only `choices[0]` is used. `content` may be `null`. Text and tool calls together are both kept.
- A reply with no text (whitespace counts as none) and no tool requests raises
  `APIError("the model returned an empty reply")`. Duplicate tool-call ids raise
  `APIError("duplicate tool call ids")`.
- The body is read with a cap of `max_response_bytes` (5 MiB): a larger `Content-Length`, or more
  bytes than that while streaming, is `APIError("malformed reply from the model API")`.
- Text the model writes cannot crash the loop: tool arguments that are invalid JSON, nested
  100,000 levels deep, contain a 5000-digit integer, or contain `NaN` / `Infinity` (not JSON) are
  kept as the raw string (the registry then returns an `InvalidArgumentsError` observation). A reply
  body like that is a malformed reply.
- A tool-call id or name must be non-blank, at most 256 characters and UTF-8 encodable; otherwise
  the reply is malformed. (Two ids differing only by lone surrogates would both become the same
  `?`-filled id when the history is replayed.)
- Characters UTF-8 cannot encode (lone surrogates, from a badly decoded document or a `\ud800`
  escape in a model reply) are replaced by `?` when a request is built, so one bad character cannot
  make every later request fail.

## Errors and rate limits

| HTTP status | Groq's meaning (paraphrased) | Client behaviour |
|---|---|---|
| 400 | invalid syntax in the request | `APIError("the model API returned HTTP 400")`, not retried |
| 401, 403 | missing or invalid credentials, or no permission | `APIError("authentication failed")`, not retried |
| 413 | request body too large | `APIError` with the status, not retried |
| 429 | too many requests in a time frame | `RateLimitError`, retried |
| 5xx (Groq documents 500, 502, 503) | server or upstream trouble | `APIError` with the status, retried |
| other 4xx and 3xx | not documented here | `APIError` with the status, not retried |

- Source: <https://console.groq.com/docs/errors>, read 2026-12-21.
- **`Retry-After`:** "only set if you hit the rate limit and status code 429 is returned", and its
  format is seconds (example value `2`). The client honours a plain non-negative integer, capped at
  10 s, and ignores anything else (an HTTP date, a decimal, `1e1`). It reads the header on any
  retried status, not only 429 (harmless: a 5xx carrying it is treated the same way). Source:
  <https://console.groq.com/docs/rate-limits>, read 2026-12-21. Groq also documents
  `x-ratelimit-*` headers; the client does not use them.

## Time bound (best effort)

Spec section 4 promises a worst case of `(llm_max_retries + 1) * llm_timeout_seconds + backoff`
(about 93 s with the defaults). **That figure holds only for a server that goes silent.** The real
ceiling is higher, even for a server that is merely slow and not hostile:

- `llm_timeout_seconds` (T) is applied to connect, write, read and pool separately (library
  behaviour: httpx's per-phase timeouts). A server can take almost T to accept the connection and
  almost T more before the first byte of the headers, with no timeout firing.
- httpx's read timeout restarts with every chunk received, so it never fires for a server that sends
  a byte just inside T.
- The response body gets its own wall-clock deadline of T, counted from when the headers arrived, so
  a body dripped out slowly ends in `LLMTimeoutError` and is retried. A slow model that spends most
  of T before its first byte is **not** penalised. The deadline is checked when a chunk arrives, so
  a read that stalls can overshoot it by up to one read timeout.
- The header phase has no wall-clock limit of its own: a server that dribbles out the headers (the
  header size limit in h11 is about 16 KiB, from memory, **unverified**) can keep an attempt open
  much longer.
- A `Retry-After` of 10 s on every retry makes the backoff 20 s with two retries, not 3 s.

So for a slow but honest server, one attempt can take roughly connect T + header wait T + body T +
overshoot T, about 4 T (120 s by default), and `send` up to `(llm_max_retries + 1)` times that plus
the backoff: around 6 minutes with the defaults, and far more at the maximum settings (10 retries,
600 s). This is derived from the per-phase model above, not measured.

A hard guarantee would need a watchdog thread that closes the response; that is not built because
it adds a thread for a threat (a hostile API host) the provider's own TLS endpoint makes unlikely.
Dividing the per-phase timeouts instead would cut off slow but valid non-streaming completions.

## Context and prompt limits

- `openai/gpt-oss-120b`: context window **131,072 tokens**, maximum output **65,536 tokens**.
  Source: <https://console.groq.com/docs/model/openai/gpt-oss-120b>, read 2026-12-21.
- The client does not count tokens (a non-goal). Prompt size is kept down by `MAX_OBSERVATION_CHARS`,
  `MAX_CHUNK_CHARS`, `TOP_K` and `MAX_SEARCHES`. A prompt over the limit comes back as HTTP 400 or
  413 and becomes an `APIError` with the status.

## Embeddings

- The Groq models page lists no embedding model and the API reference endpoint list has no
  embeddings section (chat, responses, audio, models, batches, files, fine tuning). The last part of
  the API reference page was not read, so "Groq has no embeddings endpoint" is **unverified**.
  Sources: <https://console.groq.com/docs/models>, <https://console.groq.com/docs/api-reference>,
  read 2026-12-21.
- The project therefore treats embeddings as a separate client (default local `fastembed`,
  `BAAI/bge-small-en-v1.5`), and `EMBEDDING_API_KEY` stays empty.

## Logging

- Logger `agentic_rag.llm`: one `DEBUG` line per attempt (attempt number, the status or the
  exception class, duration) and one `WARNING` per retry. Never headers, keys, prompts, passages,
  response bodies or URLs.
- httpx logs `HTTP Request: POST <full url>` at INFO and httpcore logs connection details at DEBUG,
  outside our control. `agentic_rag.llm.quiet_http_client_loggers()` keeps both at WARNING. It is
  **not** called at import: logging is configured once, by the CLI (spec 22), which must call it
  next to its own setup, and so must any script that makes LLM calls (`scripts/run_live.py`,
  `scripts/compare_basic_vs_agentic.py`).

## Privacy

The full prompt, including passages retrieved from the user's own documents, is sent on every call
to the provider at `LLM_BASE_URL` (Groq by default, Google if configured for Gemini, see above).
The README states this (spec 28).
