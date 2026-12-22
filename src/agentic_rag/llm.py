"""OpenAI-compatible HTTP LLM client with bounded retries and safe error mapping."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Sequence
from typing import Any, Protocol

import httpx

from agentic_rag.config import Settings
from agentic_rag.errors import APIError, LLMError, LLMTimeoutError, RateLimitError
from agentic_rag.models import LLMResponse, Message, ToolRequest, ToolSchema

logger = logging.getLogger(__name__)

_MAX_BACKOFF_SECONDS = 10.0
# Longest tool-call id or name accepted from a reply. Both are model-written, stored in the history
# and replayed on every later request, so they are bounded like any other model text.
_MAX_ID_CHARS = 256
_now = time.monotonic  # module-level alias so tests can fake the clock without touching `time`


def quiet_http_client_loggers() -> None:
    """Keep the ``httpx`` and ``httpcore`` loggers at WARNING.

    httpx logs ``HTTP Request: POST <full url> ...`` at INFO and httpcore logs connection details
    at DEBUG. Neither goes through our sanitising, and spec requirement 12 forbids the URL (and any
    query string) in log records. Logging is configured once, in the CLI (spec 22) and in scripts
    that make LLM calls, so they call this next to their own setup. It is not done at import time:
    that would change global logging state for every other httpx user in the process.
    """
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)


def _clean(text: str) -> str:
    """Replace characters UTF-8 cannot encode (lone surrogates) with ``?``.

    A lone surrogate can arrive in a model reply (the JSON escape ``\\ud800``) or from a badly
    decoded document. Left in the history it would make every later request fail to encode, which
    would end the whole conversation over one bad character.
    """
    return text.encode("utf-8", "replace").decode("utf-8")


class LLMClient(Protocol):
    """Protocol implemented by real and fake LLM clients."""

    def send(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSchema],
        system: str,
    ) -> LLMResponse:
        """Send a conversation and tool schemas to the model and return its reply."""


def _serialize_tool_call(request: ToolRequest) -> dict[str, Any]:
    """Serialize one earlier tool call for replay in an assistant message."""
    call: dict[str, Any] = {
        "id": _clean(request.id),
        "type": "function",
        "function": {
            "name": _clean(request.name),
            "arguments": (
                json.dumps(request.arguments)
                if isinstance(request.arguments, dict)
                else _clean(request.arguments)
            ),
        },
    }
    # Sent only if the provider gave one, so requests to other providers do not change.
    if request.thought_signature is not None:
        call["extra_content"] = {"google": {"thought_signature": request.thought_signature}}
    return call


def _parse_thought_signature(call: dict[str, Any]) -> str | None:
    """Return ``extra_content.google.thought_signature`` from a reply's tool call, if usable.

    Only this one string is kept, so no other provider data is replayed. A value that cannot be
    encoded is dropped: altering it would not help, as the provider needs it unchanged.
    """
    extra = call.get("extra_content")
    google = extra.get("google") if isinstance(extra, dict) else None
    signature = google.get("thought_signature") if isinstance(google, dict) else None
    if not isinstance(signature, str) or not signature:
        return None
    try:
        signature.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return signature


def _build_request_body(
    model_name: str,
    messages: Sequence[Message],
    tools: Sequence[ToolSchema],
    system: str,
) -> dict[str, Any]:
    """Serialize messages, system prompt, and tools into a Chat Completions JSON body."""
    payload_messages: list[dict[str, Any]] = []
    if system:
        payload_messages.append({"role": "system", "content": _clean(system)})

    for msg in messages:
        if msg.role == "tool":
            # Message.__post_init__ guarantees a non-empty tool_call_id.
            payload_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": _clean(msg.tool_call_id or ""),
                    "content": _clean(msg.content),
                }
            )
        elif msg.role == "assistant" and msg.tool_requests:
            # json.dumps escapes non-ASCII (ensure_ascii), so a dict of arguments is always safe;
            # a raw string kept from an invalid reply is cleaned like any other text.
            tool_calls = [_serialize_tool_call(req) for req in msg.tool_requests]
            payload_messages.append(
                {
                    "role": "assistant",
                    "content": _clean(msg.content) if msg.content else None,
                    "tool_calls": tool_calls,
                }
            )
        else:
            payload_messages.append({"role": msg.role, "content": _clean(msg.content)})

    body: dict[str, Any] = {
        "model": model_name,
        "messages": payload_messages,
    }
    if tools:
        body["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools
        ]
    return body


def _reject_constant(_name: str) -> Any:
    """``json.loads`` hook: refuse NaN and Infinity, which JSON does not allow.

    Python accepts them by default and ``json.dumps`` would write them back as bare tokens when
    the history is replayed, which a strict provider may reject. The ValueError is caught by the
    callers like any other invalid JSON.
    """
    raise ValueError("non-finite number in JSON")


def _is_safe_identifier(value: str) -> bool:
    """True if a tool-call id or name is non-blank, short and UTF-8 encodable.

    Two ids that differ only by lone surrogates would look distinct in a reply but both turn into
    ``?``-filled copies of each other when replayed (see ``_clean``), and the provider would then
    see duplicate ``tool_call_id`` values on every later request.
    """
    if not value.strip() or len(value) > _MAX_ID_CHARS:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any] | str:
    """Parse tool-call arguments JSON string into a dict, or keep raw string if invalid."""
    if isinstance(raw_args, dict):
        return raw_args
    if not isinstance(raw_args, str):
        raise APIError("malformed reply from the model API")
    try:
        parsed = json.loads(raw_args, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        # ValueError covers JSONDecodeError and an integer literal over Python's 4300-digit limit;
        # RecursionError is deeply nested JSON. The text is model-written, so none of these may
        # crash the loop: keep the raw string and let the registry report the invalid arguments.
        return raw_args
    if isinstance(parsed, dict):
        return parsed
    return raw_args


def _parse_response_body(raw_bytes: bytes) -> LLMResponse:
    """Parse a raw Chat Completions JSON response into an ``LLMResponse``."""
    data: Any
    try:
        data = json.loads(raw_bytes, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        # ValueError covers JSONDecodeError, UnicodeDecodeError and a huge integer literal;
        # RecursionError is deeply nested JSON (the size cap still allows millions of levels).
        # Not raised here: JSONDecodeError keeps the whole body in `.doc`, and raising inside the
        # except block would attach it to our error as __context__.
        data = None

    if not isinstance(data, dict):
        raise APIError("malformed reply from the model API")

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise APIError("malformed reply from the model API")

    first = choices[0]
    if not isinstance(first, dict):
        raise APIError("malformed reply from the model API")

    message = first.get("message")
    if not isinstance(message, dict):
        raise APIError("malformed reply from the model API")

    raw_content = message.get("content")
    if raw_content is None:
        text = ""
    elif isinstance(raw_content, str):
        text = raw_content
    else:
        raise APIError("malformed reply from the model API")

    raw_tool_calls = message.get("tool_calls")
    tool_requests: list[ToolRequest] = []
    seen_ids: set[str] = set()

    if raw_tool_calls is not None:
        if not isinstance(raw_tool_calls, list):
            raise APIError("malformed reply from the model API")
        for call in raw_tool_calls:
            if not isinstance(call, dict):
                raise APIError("malformed reply from the model API")
            call_id = call.get("id")
            fn = call.get("function")
            if not isinstance(call_id, str) or not _is_safe_identifier(call_id):
                raise APIError("malformed reply from the model API")
            if not isinstance(fn, dict):
                raise APIError("malformed reply from the model API")
            name = fn.get("name")
            if not isinstance(name, str) or not _is_safe_identifier(name) or "arguments" not in fn:
                raise APIError("malformed reply from the model API")
            if call_id in seen_ids:
                raise APIError("duplicate tool call ids")
            seen_ids.add(call_id)
            arguments = _parse_tool_arguments(fn["arguments"])
            request: ToolRequest | None
            try:
                request = ToolRequest(
                    id=call_id,
                    name=name,
                    arguments=arguments,
                    thought_signature=_parse_thought_signature(call),
                )
            except ValueError:
                # The checks above are stricter today; this keeps a future tightening of
                # ToolRequest from escaping send() as a bare ValueError. Raised outside the block.
                request = None
            if request is None:
                raise APIError("malformed reply from the model API")
            tool_requests.append(request)

    if not text.strip() and not tool_requests:
        raise APIError("the model returned an empty reply")

    return LLMResponse(text=text, tool_requests=tuple(tool_requests))


def _compute_backoff_seconds(retry_number: int, retry_after_header: str | None) -> float:
    """Compute wait time before retry ``retry_number`` (1-indexed)."""
    if retry_after_header is not None:
        raw = retry_after_header.strip()
        # HTTP's delay-seconds is a plain non-negative integer. float() would also accept "1e1",
        # "1_0" and non-ASCII digits, so check the characters first; anything else (an HTTP date,
        # a decimal) falls through to the default backoff.
        if raw.isascii() and raw.isdigit():
            digits = raw.lstrip("0") or "0"
            # Anything over two digits is above the cap anyway. Checking the length first also
            # keeps int() away from a multi-thousand-digit header (Python refuses those).
            if len(digits) > 2:
                return _MAX_BACKOFF_SECONDS
            return min(float(int(digits)), _MAX_BACKOFF_SECONDS)
    # The exponent is capped: 2 ** 10 is already over the 10 s limit, and float(2 ** 1024) raises
    # OverflowError, which would escape send() on a very long retry loop.
    return min(float(2 ** min(retry_number - 1, 10)), _MAX_BACKOFF_SECONDS)


def _read_bounded_body(response: httpx.Response, max_bytes: int, deadline: float) -> bytes:
    """Read the body up to ``max_bytes`` and ``deadline`` (a ``_now()`` time).

    httpx's read timeout restarts on every chunk, so a server dripping one byte per interval would
    never trip it. The deadline bounds the whole body read; passing it raises
    ``httpx.ReadTimeout``, which the caller maps to ``LLMTimeoutError`` and retries like any other
    timeout. It is checked when a chunk arrives, so a stalled read can overshoot by up to one read
    timeout. Best effort by design; see "Time bound" in docs/llm-provider.md.
    """
    content_length = response.headers.get("content-length")
    if content_length is not None:
        try:
            declared = int(content_length.strip())
        except ValueError:
            declared = -1
        if declared > max_bytes:
            raise APIError("malformed reply from the model API")

    chunks: list[bytes] = []
    total = 0
    for chunk in response.iter_bytes():
        if _now() > deadline:
            raise httpx.ReadTimeout("response body read exceeded the time limit")
        total += len(chunk)
        if total > max_bytes:
            raise APIError("malformed reply from the model API")
        chunks.append(chunk)
    return b"".join(chunks)


def _map_status_error(status: int) -> tuple[LLMError, bool]:
    """Map an HTTP status code to ``(LLMError, retryable)``."""
    if status == 429:
        return RateLimitError("the model API rate limit was exceeded"), True
    if status in (401, 403):
        return APIError("authentication failed"), False
    if 500 <= status <= 599:
        return APIError(f"the model API returned HTTP {status}"), True
    return APIError(f"the model API returned HTTP {status}"), False


class OpenAICompatibleLLMClient:
    """Thin ``httpx`` client for OpenAI-compatible Chat Completions endpoints."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        # load_settings already validated the URL and stripped any trailing slash.
        self._endpoint = f"{settings.llm_base_url}/chat/completions"
        self._api_key = settings.llm_api_key
        self._model_name = settings.model_name
        self._timeout_seconds = settings.llm_timeout_seconds
        self._timeout = httpx.Timeout(settings.llm_timeout_seconds)
        self._max_retries = settings.llm_max_retries
        self._max_response_bytes = settings.max_response_bytes
        self._sleep = sleep
        self._owns_client = http_client is None
        self._http_client = (
            http_client if http_client is not None else httpx.Client(timeout=self._timeout)
        )

    def close(self) -> None:
        """Close the owned HTTP client, if any."""
        if self._owns_client:
            self._http_client.close()

    def send(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSchema],
        system: str,
    ) -> LLMResponse:
        """Send a request with bounded retries and safe error mapping."""
        body = _build_request_body(self._model_name, messages, tools, system)
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            # httpx decompresses each chunk before the size cap sees it, so a small compressed
            # reply could expand far past max_response_bytes in memory. A chat reply gains little
            # from compression; ask for none.
            "Accept-Encoding": "identity",
        }
        max_attempts = self._max_retries + 1
        last_error: LLMError = APIError("could not reach the model API")

        for attempt in range(1, max_attempts + 1):
            start = _now()
            retry_after: str | None = None
            retryable = False
            outcome = "no response"  # what the one DEBUG line below reports
            # No `raise` inside an `except` below: the error is mapped, then raised after the block,
            # so the httpx exception (whose text can hold the URL or headers) is never attached to
            # ours as __context__, not even with `from None`.
            try:
                try:
                    with self._http_client.stream(
                        "POST",
                        self._endpoint,
                        headers=headers,
                        json=body,
                        timeout=self._timeout,
                        # A redirect would resend the prompt body to another origin, even with an
                        # injected client that follows redirects.
                        follow_redirects=False,
                    ) as response:
                        status = response.status_code
                        outcome = f"status={status}"
                        if 200 <= status < 300:
                            outcome = f"status={status} (body not usable)"
                            # The body gets its own budget, counted from when the headers arrived:
                            # a slow model may legitimately spend most of the timeout before the
                            # first byte, and that must not make a good reply count as late.
                            deadline = _now() + self._timeout_seconds
                            raw_bytes = _read_bounded_body(
                                response, self._max_response_bytes, deadline
                            )
                            reply = _parse_response_body(raw_bytes)
                            outcome = f"status={status}"
                            return reply
                        retry_after = response.headers.get("retry-after")
                        last_error, retryable = _map_status_error(status)
                except httpx.TimeoutException as exc:
                    outcome = type(exc).__name__
                    last_error = LLMTimeoutError("the model API timed out")
                    retryable = True
                except httpx.DecodingError as exc:
                    outcome = type(exc).__name__
                    last_error = APIError("malformed reply from the model API")
                except httpx.RequestError as exc:
                    outcome = type(exc).__name__
                    last_error = APIError("could not reach the model API")
                except (httpx.InvalidURL, UnicodeError) as exc:
                    # A malformed base URL, or a tool schema httpx cannot encode as UTF-8.
                    # Retrying cannot help.
                    outcome = type(exc).__name__
                    last_error = APIError("could not build the model request")
            finally:
                # One line per attempt, on every path (success, mapped failure, our own APIError).
                # The status or the exception class only: str(exc) can hold the URL or the request.
                logger.debug(
                    "LLM attempt %d/%d ended with %s in %.3fs",
                    attempt,
                    max_attempts,
                    outcome,
                    _now() - start,
                )

            if not retryable or attempt == max_attempts:
                raise last_error from None

            wait_seconds = _compute_backoff_seconds(attempt, retry_after)
            logger.warning(
                "Retrying LLM request (%d/%d) after %.2fs due to %s",
                attempt,
                self._max_retries,
                wait_seconds,
                type(last_error).__name__,
            )
            self._sleep(wait_seconds)

        raise last_error from None


def build_llm_client(
    settings: Settings,
    http_client: httpx.Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> LLMClient:
    """Construct the configured ``LLMClient``.

    When no ``http_client`` is passed, the returned client owns a connection pool for the life of
    the process (the CLI makes one client per run). Tests inject a mock-transport client instead.
    """
    return OpenAICompatibleLLMClient(settings, http_client=http_client, sleep=sleep)
