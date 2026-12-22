"""Offline unit tests for agentic_rag.llm using httpx.MockTransport."""

from __future__ import annotations

import dataclasses
import inspect
import json
import logging
import os
import subprocess
import sys
import traceback
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, get_type_hints

import httpx
import pytest

from agentic_rag import llm as llm_module
from agentic_rag.config import Settings
from agentic_rag.errors import APIError, LLMTimeoutError, RateLimitError
from agentic_rag.llm import (
    LLMClient,
    OpenAICompatibleLLMClient,
    build_llm_client,
    quiet_http_client_loggers,
)
from agentic_rag.models import LLMResponse, Message, ToolRequest, ToolSchema
from tests.fakes import FakeLLM
from tests.helpers import make_settings

_SEARCH_TOOL = ToolSchema(
    name="search_documents",
    description="Search indexed documents.",
    parameters={"type": "object", "properties": {"query": {"type": "string"}}},
)


def _settings(tmp_path: Path, **overrides: str) -> Settings:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir(exist_ok=True)
    return make_settings(corpus_dir, tmp_path / "index", **overrides)


def _ok_reply(
    content: str | None = "Hello",
    tool_calls: list[dict[str, Any]] | None = None,
    extra_choices: list[dict[str, Any]] | None = None,
) -> httpx.Response:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    choices: list[dict[str, Any]] = [{"index": 0, "message": message}]
    if extra_choices:
        choices.extend(extra_choices)
    return httpx.Response(200, json={"choices": choices})


# A scripted outcome: a factory (so every attempt, and every test, gets a fresh Response) or an
# exception to raise from the transport.
_Outcome = Callable[[], httpx.Response] | Exception


def _reply(
    status: int, text: str = "", headers: dict[str, str] | None = None
) -> Callable[[], httpx.Response]:
    return lambda: httpx.Response(status, text=text, headers=headers)


def _ok(content: str = "ok") -> Callable[[], httpx.Response]:
    return lambda: _ok_reply(content=content)


def _scripted(
    outcomes: Sequence[_Outcome],
) -> tuple[Callable[[httpx.Request], httpx.Response], list[httpx.Request]]:
    """Return a transport handler that plays *outcomes* in order, and the requests it saw."""
    queue = list(outcomes)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item()

    return handler, seen


def _client(
    tmp_path: Path,
    handler: Callable[[httpx.Request], httpx.Response],
    sleeps: list[float] | None = None,
    settings: Settings | None = None,
    http_client: httpx.Client | None = None,
) -> LLMClient:
    return build_llm_client(
        settings if settings is not None else _settings(tmp_path),
        http_client=http_client or httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=sleeps.append if sleeps is not None else (lambda _seconds: None),
    )


def _send(client: LLMClient) -> LLMResponse:
    return client.send([Message(role="user", content="q")], [], "")


def _build_no_sleep(settings: Settings, http_client: httpx.Client) -> LLMClient:
    """Build a client that never really sleeps, even if a retry sneaks into a test."""
    return build_llm_client(settings, http_client=http_client, sleep=lambda _seconds: None)


@pytest.fixture(autouse=True)
def _quiet_http_loggers() -> Iterator[None]:
    """Do what the CLI's logging setup does, and undo it so other tests see the original levels."""
    saved = {name: logging.getLogger(name).level for name in ("httpx", "httpcore")}
    quiet_http_client_loggers()
    yield
    for name, level in saved.items():
        logging.getLogger(name).setLevel(level)


def test_fake_llm_matches_protocol() -> None:
    fake: LLMClient = FakeLLM([LLMResponse(text="ok")])
    reply = fake.send([Message(role="user", content="hi")], [], "")
    assert reply.text == "ok"


def test_fake_llm_send_signature_matches_the_protocol() -> None:
    # `mypy src` does not look at tests, so the annotation above is not checked by the type
    # checker. Compare the parameters directly so a drift in FakeLLM.send fails here.
    def shape(function: Callable[..., Any]) -> list[tuple[str, Any]]:
        return [
            (name, parameter.kind)
            for name, parameter in inspect.signature(function).parameters.items()
            if name != "self"
        ]

    assert shape(FakeLLM.send) == shape(LLMClient.send)
    assert shape(OpenAICompatibleLLMClient.send) == shape(LLMClient.send)
    # Names and kinds are not enough: a send() that returned the wrong type must fail too.
    expected_hints = get_type_hints(LLMClient.send)
    assert get_type_hints(FakeLLM.send) == expected_hints
    assert get_type_hints(OpenAICompatibleLLMClient.send) == expected_hints


def test_build_llm_client_without_injected_client(tmp_path: Path) -> None:
    client = build_llm_client(_settings(tmp_path))
    assert isinstance(client, OpenAICompatibleLLMClient)
    client.close()  # the client owns its httpx.Client; close it so no ResourceWarning leaks


def test_text_only_reply_and_request_shape(tmp_path: Path) -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/openai/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-key"
        captured.append(json.loads(request.content))
        return _ok_reply(content="The answer is 42.")

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = _build_no_sleep(_settings(tmp_path), http_client=http_client)
    resp = client.send(
        [
            Message(role="user", content="What is the answer?"),
            Message(
                role="assistant",
                content="",
                tool_requests=(
                    ToolRequest(id="c1", name="search_documents", arguments={"query": "42"}),
                ),
            ),
            Message(role="tool", content="Passage says 42.", tool_call_id="c1"),
        ],
        [_SEARCH_TOOL],
        "Be concise.",
    )
    assert resp.text == "The answer is 42."
    assert resp.tool_requests == ()
    body = captured[0]
    assert body["model"] == "test-model"
    assert body["messages"][0] == {"role": "system", "content": "Be concise."}
    assert body["messages"][2] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "search_documents", "arguments": '{"query": "42"}'},
            }
        ],
    }
    assert body["messages"][3] == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": "Passage says 42.",
    }
    assert body["tools"][0]["type"] == "function"
    assert body["tools"][0]["function"]["name"] == "search_documents"


def test_single_and_multiple_tool_requests_and_first_choice_only(tmp_path: Path) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return _ok_reply(
            content="Searching...",
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "search_documents", "arguments": '{"query": "Q2 budget"}'},
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "search_documents", "arguments": '{"query": "Q3 budget"}'},
                },
            ],
            extra_choices=[{"index": 1, "message": {"role": "assistant", "content": "ignored"}}],
        )

    client = _build_no_sleep(
        _settings(tmp_path),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    resp = client.send([Message(role="user", content="budgets")], [_SEARCH_TOOL], "")
    assert resp.text == "Searching..."
    assert len(resp.tool_requests) == 2
    assert resp.tool_requests[0] == ToolRequest(
        id="call_1", name="search_documents", arguments={"query": "Q2 budget"}
    )
    assert resp.tool_requests[1].id == "call_2"


@pytest.mark.parametrize("bad_args", ["{not json", '["a", "b"]'])
def test_invalid_or_non_object_tool_arguments_kept_raw(tmp_path: Path, bad_args: str) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return _ok_reply(
            content=None,
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "search_documents", "arguments": bad_args},
                }
            ],
        )

    client = _build_no_sleep(
        _settings(tmp_path),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    resp = client.send([Message(role="user", content="q")], [_SEARCH_TOOL], "")
    assert resp.tool_requests[0].arguments == bad_args


@pytest.mark.parametrize("content", ["", "   \n\t "])
def test_empty_reply_raises_api_error(tmp_path: Path, content: str) -> None:
    client = _build_no_sleep(
        _settings(tmp_path),
        http_client=httpx.Client(
            transport=httpx.MockTransport(lambda _r: _ok_reply(content=content, tool_calls=[]))
        ),
    )
    with pytest.raises(APIError, match="the model returned an empty reply"):
        client.send([Message(role="user", content="q")], [], "")


def test_duplicate_tool_call_ids_raises_api_error(tmp_path: Path) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        call = {
            "id": "dup",
            "type": "function",
            "function": {"name": "search_documents", "arguments": "{}"},
        }
        return _ok_reply(content=None, tool_calls=[call, call])

    client = _build_no_sleep(
        _settings(tmp_path),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(APIError, match="duplicate tool call ids"):
        client.send([Message(role="user", content="q")], [], "")


@pytest.mark.parametrize("status", [401, 403])
def test_auth_failures_not_retried_exact_message(tmp_path: Path, status: int) -> None:
    sleeps: list[float] = []
    handler, seen = _scripted([_reply(status, "bad key details")])
    client = _client(tmp_path, handler, sleeps)
    with pytest.raises(APIError) as exc_info:
        _send(client)
    assert str(exc_info.value) == "authentication failed"
    assert len(seen) == 1
    assert sleeps == []


def test_400_not_retried(tmp_path: Path) -> None:
    handler, seen = _scripted([_reply(400, "bad request")])
    with pytest.raises(APIError) as exc_info:
        _send(_client(tmp_path, handler))
    assert str(exc_info.value) == "the model API returned HTTP 400"
    assert len(seen) == 1


def test_500_then_success_waits_default_backoff(tmp_path: Path) -> None:
    sleeps: list[float] = []
    handler, seen = _scripted([_reply(500, "server error"), _ok("recovered")])
    assert _send(_client(tmp_path, handler, sleeps)).text == "recovered"
    assert len(seen) == 2
    assert sleeps == [1.0]


def test_timeout_then_success(tmp_path: Path) -> None:
    sleeps: list[float] = []
    handler, seen = _scripted([httpx.ReadTimeout("timed out"), _ok("recovered")])
    assert _send(_client(tmp_path, handler, sleeps)).text == "recovered"
    assert len(seen) == 2
    assert sleeps == [1.0]


def test_429_then_success_honors_retry_after_over_default_backoff(tmp_path: Path) -> None:
    # The 500 comes first so the 429 is retry 2, whose default backoff is 2 s. Retry-After: 3
    # differs from both 1 s and 2 s, so ignoring the header cannot pass.
    sleeps: list[float] = []
    handler, _ = _scripted(
        [_reply(500), _reply(429, "slow down", {"Retry-After": "3"}), _ok("recovered")]
    )
    assert _send(_client(tmp_path, handler, sleeps)).text == "recovered"
    assert sleeps == [1.0, 3.0]


@pytest.mark.parametrize(
    ("retry_after", "expected_sleep"),
    [
        ("0", 0.0),
        ("2", 2.0),
        ("600", 10.0),  # capped
        ("0005", 5.0),  # leading zeros are still the number 5
        ("9" * 5000, 10.0),  # int() refuses 4300+ digits; the length is checked first
        ("Wed, 21 Oct 2015 07:28:00 GMT", 1.0),  # an HTTP date is ignored
        ("2.5", 1.0),  # delay-seconds is an integer
        ("1e1", 1.0),
        ("1_0", 1.0),
        ("-3", 1.0),
        ("", 1.0),
    ],
)
def test_retry_after_parsing(tmp_path: Path, retry_after: str, expected_sleep: float) -> None:
    sleeps: list[float] = []
    handler, _ = _scripted([_reply(429, headers={"Retry-After": retry_after}), _ok()])
    _send(_client(tmp_path, handler, sleeps))
    assert sleeps == [expected_sleep]


@pytest.mark.parametrize(
    ("make_outcomes", "error_type", "message"),
    [
        (lambda: [_reply(429)] * 3, RateLimitError, "the model API rate limit was exceeded"),
        (lambda: [_reply(500)] * 3, APIError, "the model API returned HTTP 500"),
        (
            lambda: [_reply(500), _reply(500), _reply(429)],
            RateLimitError,
            "the model API rate limit was exceeded",
        ),
        (
            lambda: [_reply(429), _reply(429), _reply(503)],
            APIError,
            "the model API returned HTTP 503",
        ),
        (
            lambda: [httpx.ReadTimeout("t"), httpx.ConnectTimeout("t"), httpx.PoolTimeout("t")],
            LLMTimeoutError,
            "the model API timed out",
        ),
    ],
    ids=["429s", "500s", "mixed-ends-429", "mixed-ends-503", "timeouts"],
)
def test_retries_exhausted_raises_last_mapped_error(
    tmp_path: Path,
    make_outcomes: Callable[[], list[_Outcome]],
    error_type: type[Exception],
    message: str,
) -> None:
    sleeps: list[float] = []
    handler, seen = _scripted(make_outcomes())
    with pytest.raises(error_type) as exc_info:
        _send(_client(tmp_path, handler, sleeps))
    assert type(exc_info.value) is error_type
    assert str(exc_info.value) == message
    assert len(seen) == 3  # llm_max_retries (2) + 1
    assert sleeps == [1.0, 2.0]


def test_zero_retries_means_one_attempt_and_no_sleep(tmp_path: Path) -> None:
    sleeps: list[float] = []
    handler, seen = _scripted([_reply(500)])
    client = _client(tmp_path, handler, sleeps, settings=_settings(tmp_path, LLM_MAX_RETRIES="0"))
    with pytest.raises(APIError, match="HTTP 500"):
        _send(client)
    assert len(seen) == 1
    assert sleeps == []


def test_logging_one_debug_per_attempt_and_one_warning_per_retry(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    handler, _ = _scripted([httpx.ReadTimeout("t") for _ in range(3)])
    with caplog.at_level(logging.DEBUG, logger="agentic_rag.llm"):
        with pytest.raises(LLMTimeoutError):
            _send(_client(tmp_path, handler))
    debug_records = [r for r in caplog.records if r.levelno == logging.DEBUG]
    warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(debug_records) == 3
    assert len(warning_records) == 2
    assert all(r.name == "agentic_rag.llm" for r in caplog.records)
    # The failure class is logged, never the exception text.
    assert any("ReadTimeout" in r.getMessage() for r in debug_records)


@pytest.mark.parametrize(
    ("env_timeout", "expected"),
    [(None, 30.0), ("12.5", 12.5)],
    ids=["default", "override"],
)
def test_timeout_covers_connect_read_write_pool_even_with_injected_client(
    tmp_path: Path, env_timeout: str | None, expected: float
) -> None:
    seen: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.extensions["timeout"])
        return _ok_reply()

    env = {"LLM_TIMEOUT_SECONDS": env_timeout} if env_timeout is not None else {}
    # The injected client's own default (5 s) must not win over the setting.
    injected = httpx.Client(transport=httpx.MockTransport(handler), timeout=5.0)
    client = _client(tmp_path, handler, settings=_settings(tmp_path, **env), http_client=injected)
    _send(client)
    assert seen == [{"connect": expected, "read": expected, "write": expected, "pool": expected}]


def test_slow_drip_body_hits_the_wall_clock_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # httpx's read timeout restarts with every chunk, so a server sending one byte every 20 s
    # never trips it. The client's own deadline (llm_timeout_seconds per attempt) must.
    clock = [0.0]
    consumed: list[int] = []
    monkeypatch.setattr(llm_module, "_now", lambda: clock[0])

    def drip() -> Iterator[bytes]:
        for i in range(100):
            consumed.append(i)
            clock[0] += 20.0
            yield b" "

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=drip())

    client = _client(tmp_path, handler, settings=_settings(tmp_path, LLM_MAX_RETRIES="0"))
    with caplog.at_level(logging.DEBUG, logger="agentic_rag.llm"):
        with pytest.raises(LLMTimeoutError, match="timed out"):
            _send(client)
    assert len(consumed) == 2  # stopped as soon as the 30 s deadline passed, not after 100 chunks
    # One DEBUG line for the attempt, even though it got a 200 and then failed reading the body.
    debug_lines = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert len(debug_lines) == 1
    assert "ReadTimeout" in debug_lines[0]


def test_slow_first_byte_does_not_make_a_good_reply_late(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A non-streaming completion legitimately spends most of the timeout before the first byte.
    # The body's deadline counts from when the headers arrived, so that is not a timeout.
    clock = [0.0]
    monkeypatch.setattr(llm_module, "_now", lambda: clock[0])

    def handler(_request: httpx.Request) -> httpx.Response:
        clock[0] = 31.0  # past the 30 s timeout since the attempt began
        return _ok_reply(content="late but fine")

    # No retries: a retry would start a fresh attempt (and a fresh deadline) and hide the bug.
    client = _client(tmp_path, handler, settings=_settings(tmp_path, LLM_MAX_RETRIES="0"))
    assert _send(client).text == "late but fine"


_VALID_BODY = json.dumps(
    {"choices": [{"message": {"role": "assistant", "content": "hi"}}]}
).encode()


def _plain_body() -> httpx.Response:
    return httpx.Response(200, content=_VALID_BODY)  # carries Content-Length


def _chunked_body() -> httpx.Response:
    def pieces() -> Iterator[bytes]:
        for i in range(0, len(_VALID_BODY), 7):
            yield _VALID_BODY[i : i + 7]

    return httpx.Response(200, content=pieces())  # Transfer-Encoding: chunked, no Content-Length


@pytest.mark.parametrize("make_response", [_plain_body, _chunked_body], ids=["length", "chunked"])
def test_body_size_cap_boundary(
    tmp_path: Path, make_response: Callable[[], httpx.Response]
) -> None:
    at_cap = dataclasses.replace(_settings(tmp_path), max_response_bytes=len(_VALID_BODY))
    handler, _ = _scripted([make_response])
    assert _send(_client(tmp_path, handler, settings=at_cap)).text == "hi"

    over_cap = dataclasses.replace(at_cap, max_response_bytes=len(_VALID_BODY) - 1)
    handler, _ = _scripted([make_response])
    with pytest.raises(APIError) as exc_info:
        _send(_client(tmp_path, handler, settings=over_cap))
    assert str(exc_info.value) == "malformed reply from the model API"


@pytest.mark.parametrize(
    "make_response",
    [
        lambda: httpx.Response(200, text="not json"),
        lambda: httpx.Response(200, json={"wrong": []}),
        lambda: httpx.Response(200, json=[]),
        lambda: httpx.Response(200, json={"choices": []}),
        lambda: httpx.Response(200, json={"choices": [{"message": {"content": 5}}]}),
        lambda: httpx.Response(
            200, headers={"Content-Encoding": "gzip"}, content=b"this is not gzip data"
        ),
    ],
    ids=["not-json", "no-choices", "list-body", "empty-choices", "bad-content", "corrupt-gzip"],
)
def test_malformed_replies_map_to_api_error_without_retry(
    tmp_path: Path, make_response: Callable[[], httpx.Response]
) -> None:
    handler, seen = _scripted([make_response])
    with pytest.raises(APIError) as exc_info:
        _send(_client(tmp_path, handler))
    assert str(exc_info.value) == "malformed reply from the model API"
    assert len(seen) == 1


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (httpx.ConnectError("dns failure"), "could not reach the model API"),
        (httpx.RemoteProtocolError("tls failure"), "could not reach the model API"),
        (httpx.TooManyRedirects("loop"), "could not reach the model API"),
        (httpx.InvalidURL("bad url"), "could not build the model request"),
    ],
    ids=["connect", "protocol", "redirects", "invalid-url"],
)
def test_transport_level_errors_map_to_api_error_without_retry(
    tmp_path: Path, error: Exception, message: str
) -> None:
    handler, seen = _scripted([error])
    with pytest.raises(APIError) as exc_info:
        _send(_client(tmp_path, handler))
    assert type(exc_info.value) is APIError
    assert str(exc_info.value) == message
    assert len(seen) == 1


def test_lone_surrogates_are_replaced_so_one_bad_character_cannot_end_the_conversation(
    tmp_path: Path,
) -> None:
    # A lone surrogate can come from a badly decoded document or from a model reply (the JSON
    # escape \ud800). UTF-8 cannot encode it; left in the history it would fail every later request.
    handler, seen = _scripted([_ok()])
    bad = "bad \ud800 text"
    messages = [
        Message(role="user", content=bad),
        Message(
            role="assistant",
            content=bad,
            tool_requests=(ToolRequest(id="c\ud800", name="n\ud800", arguments="{raw \ud800"),),
        ),
        Message(role="tool", content=bad, tool_call_id="c\ud800"),
    ]
    assert _client(tmp_path, handler).send(messages, [], bad).text == "ok"
    body = json.loads(seen[0].content)
    assert body["messages"][0]["content"] == "bad ? text"
    assert body["messages"][1]["content"] == "bad ? text"
    assert body["messages"][2]["tool_calls"][0]["function"]["arguments"] == "{raw ?"
    assert body["messages"][3]["content"] == "bad ? text"


def test_reply_with_a_lone_surrogate_does_not_poison_the_next_request(tmp_path: Path) -> None:
    reply_body = '{"choices":[{"message":{"role":"assistant","content":"hi \\ud800 there"}}]}'
    handler, seen = _scripted([_reply(200, reply_body), _ok()])
    client = _client(tmp_path, handler)
    first = _send(client)
    followup = [Message(role="assistant", content=first.text), Message(role="user", content="q")]
    assert client.send(followup, [], "").text == "ok"
    assert len(seen) == 2


def test_unencodable_tool_schema_maps_to_api_error(tmp_path: Path) -> None:
    # Tool schemas are written by the project, not the model, so they are not cleaned; if one is
    # not UTF-8 encodable the failure must still be an LLMError, and no request goes out.
    handler, seen = _scripted([_ok()])
    bad_tool = ToolSchema(name="t", description="x", parameters={"title": "\ud800"})
    with pytest.raises(APIError) as exc_info:
        _client(tmp_path, handler).send([Message(role="user", content="q")], [bad_tool], "")
    assert str(exc_info.value) == "could not build the model request"
    assert seen == []


_BODY_SECRET = "secret-response-body"
_SENTINEL = "UNIQUE-SENTINEL-PROMPT-TEXT-98765"

_LEAK_CASES: dict[str, Callable[[], list[_Outcome]]] = {
    "401": lambda: [_reply(401, _BODY_SECRET)],
    "403": lambda: [_reply(403, _BODY_SECRET)],
    "400": lambda: [_reply(400, _BODY_SECRET)],
    "429": lambda: [_reply(429, _BODY_SECRET)] * 3,
    "500": lambda: [_reply(500, _BODY_SECRET)] * 3,
    "not-json": lambda: [_reply(200, _BODY_SECRET)],
    "missing-fields": lambda: [lambda: httpx.Response(200, json={"leak": _BODY_SECRET})],
    "oversized": lambda: [_reply(200, _BODY_SECRET * 10)],
    "corrupt-gzip": lambda: [
        lambda: httpx.Response(200, headers={"Content-Encoding": "gzip"}, content=b"nope")
    ],
    "timeout": lambda: [httpx.ReadTimeout(_BODY_SECRET) for _ in range(3)],
    "connect-error": lambda: [httpx.ConnectError(f"{_BODY_SECRET} host.internal")],
    "decoding-error": lambda: [httpx.DecodingError(_BODY_SECRET)],
}


@pytest.mark.parametrize("make_outcomes", list(_LEAK_CASES.values()), ids=list(_LEAK_CASES))
def test_no_leak_in_errors_chains_tracebacks_or_logs(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    make_outcomes: Callable[[], list[_Outcome]],
) -> None:
    handler, _ = _scripted(make_outcomes())
    settings = dataclasses.replace(_settings(tmp_path), max_response_bytes=64)
    client = _client(tmp_path, handler, settings=settings)
    with caplog.at_level(logging.DEBUG):  # the root logger: httpx and httpcore records count too
        with pytest.raises((APIError, RateLimitError, LLMTimeoutError)) as exc_info:
            client.send(
                [
                    Message(role="user", content=_SENTINEL),
                    Message(role="tool", content=_SENTINEL, tool_call_id="t1"),
                ],
                [_SEARCH_TOOL],
                _SENTINEL,
            )
    exc = exc_info.value
    # The original httpx / json exception must not ride along on ours, not even hidden.
    assert exc.__cause__ is None
    assert exc.__context__ is None
    assert caplog.records  # positive control: an empty log would make the search below vacuous
    traceback_text = "".join(traceback.format_exception(exc))
    combined = f"{exc!s} {exc!r} {traceback_text} {caplog.text}".lower()
    forbidden = (
        "test-key",
        _SENTINEL,
        _BODY_SECRET,
        "host.internal",
        "bearer",
        "authorization",
        "api.groq.com",
        "chat/completions",
    )
    for text in forbidden:
        assert text.lower() not in combined, text


def _http_library_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name.split(".")[0] in {"httpx", "httpcore"}]


def test_httpx_logs_the_full_url_unless_the_loggers_are_quieted(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Control for the test below. httpx logs 'HTTP Request: POST <full url>' at INFO, so an app
    # logging at DEBUG would put the URL (and any query string) into its logs, against
    # requirement 12. Without quiet_http_client_loggers() that is exactly what happens.
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.NOTSET)  # the fixture restores it afterwards
    handler, _ = _scripted([_ok()])
    with caplog.at_level(logging.DEBUG):
        _send(_client(tmp_path, handler))
    assert any("chat/completions" in r.getMessage() for r in _http_library_records(caplog))


def test_quiet_http_client_loggers_keeps_the_url_out_of_the_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.NOTSET)
    quiet_http_client_loggers()  # what the CLI's logging setup calls
    handler, _ = _scripted([_ok()])
    with caplog.at_level(logging.DEBUG):
        _send(_client(tmp_path, handler))
    assert _http_library_records(caplog) == []
    assert "chat/completions" not in caplog.text
    # Our own DEBUG line is still there (and still carries no URL).
    assert any(r.name == "agentic_rag.llm" for r in caplog.records)


def test_importing_llm_does_not_change_global_logging_levels() -> None:
    # Logging is configured once, by the CLI; importing the client must not touch it.
    code = (
        "import logging, agentic_rag.llm;"
        "assert logging.getLogger('httpx').level == logging.NOTSET;"
        "assert logging.getLogger('httpcore').level == logging.NOTSET"
    )
    src_dir = str(Path(llm_module.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": src_dir}
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, env=env
    )
    assert result.returncode == 0, result.stderr


def test_default_backoff_is_exponential_and_capped_at_ten_seconds(tmp_path: Path) -> None:
    # Retries 1 and 2 give 1 s and 2 s whether the formula is 2**(n-1) or n, so go further.
    sleeps: list[float] = []
    handler, seen = _scripted([_reply(500) for _ in range(6)])
    client = _client(tmp_path, handler, sleeps, settings=_settings(tmp_path, LLM_MAX_RETRIES="5"))
    with pytest.raises(APIError, match="HTTP 500"):
        _send(client)
    assert len(seen) == 6
    assert sleeps == [1.0, 2.0, 4.0, 8.0, 10.0]


def test_retry_after_is_honoured_on_a_5xx_too(tmp_path: Path) -> None:
    sleeps: list[float] = []
    handler, _ = _scripted([_reply(503, headers={"Retry-After": "7"}), _ok()])
    _send(_client(tmp_path, handler, sleeps))
    assert sleeps == [7.0]


def test_413_is_not_retried(tmp_path: Path) -> None:
    handler, seen = _scripted([_reply(413, "too large")])
    with pytest.raises(APIError) as exc_info:
        _send(_client(tmp_path, handler))
    assert str(exc_info.value) == "the model API returned HTTP 413"
    assert len(seen) == 1


def test_redirect_is_not_followed_even_with_a_client_that_follows(tmp_path: Path) -> None:
    # A followed redirect would resend the prompt body to another origin.
    handler, seen = _scripted([_reply(307, headers={"Location": "https://elsewhere.example/v1"})])
    injected = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)
    with pytest.raises(APIError) as exc_info:
        _send(_client(tmp_path, handler, http_client=injected))
    assert str(exc_info.value) == "the model API returned HTTP 307"
    assert len(seen) == 1


def test_request_asks_for_an_uncompressed_reply(tmp_path: Path) -> None:
    # httpx decompresses chunk by chunk before the size cap is checked, so ask for no compression.
    handler, seen = _scripted([_ok()])
    _send(_client(tmp_path, handler))
    assert seen[0].headers["accept-encoding"] == "identity"


def _tool_call(arguments: Any) -> dict[str, Any]:
    return {
        "id": "call_1",
        "type": "function",
        "function": {"name": "search_documents", "arguments": arguments},
    }


def test_exactly_one_tool_request_is_parsed_into_a_dict(tmp_path: Path) -> None:
    reply = _ok_reply(content=None, tool_calls=[_tool_call('{"query": "Q2 budget"}')])
    handler, _ = _scripted([lambda: reply])
    resp = _send(_client(tmp_path, handler))
    assert resp.text == ""
    assert resp.tool_requests == (
        ToolRequest(id="call_1", name="search_documents", arguments={"query": "Q2 budget"}),
    )


def test_arguments_already_a_dict_are_accepted(tmp_path: Path) -> None:
    reply = _ok_reply(content=None, tool_calls=[_tool_call({"query": "x"})])
    handler, _ = _scripted([lambda: reply])
    assert _send(_client(tmp_path, handler)).tool_requests[0].arguments == {"query": "x"}


@pytest.mark.parametrize("bad_arguments", [None, 5, ["a"]], ids=["null", "number", "list"])
def test_arguments_of_an_unexpected_type_are_a_malformed_reply(
    tmp_path: Path, bad_arguments: Any
) -> None:
    reply = _ok_reply(content=None, tool_calls=[_tool_call(bad_arguments)])
    handler, _ = _scripted([lambda: reply])
    with pytest.raises(APIError) as exc_info:
        _send(_client(tmp_path, handler))
    assert str(exc_info.value) == "malformed reply from the model API"


@pytest.mark.parametrize(
    "hostile_arguments",
    ["[" * 100_000, "1" + "0" * 5000, '{"a": ' * 100_000],
    ids=["deep-nesting", "huge-integer", "deep-object"],
)
def test_hostile_tool_arguments_are_kept_raw_instead_of_crashing(
    tmp_path: Path, hostile_arguments: str
) -> None:
    # The model writes these. They must reach the registry as an InvalidArgumentsError
    # observation, never escape send() as RecursionError or ValueError.
    reply = _ok_reply(content=None, tool_calls=[_tool_call(hostile_arguments)])
    handler, _ = _scripted([lambda: reply])
    resp = _send(_client(tmp_path, handler))
    assert resp.tool_requests[0].arguments == hostile_arguments


@pytest.mark.parametrize(
    "hostile_body",
    [b"[" * 100_000, b'{"choices": ' + b"1" + b"0" * 5000 + b"}"],
    ids=["deep-nesting", "huge-integer"],
)
def test_hostile_reply_body_is_a_malformed_reply_instead_of_crashing(
    tmp_path: Path, hostile_body: bytes
) -> None:
    handler, _ = _scripted([lambda: httpx.Response(200, content=hostile_body)])
    with pytest.raises(APIError) as exc_info:
        _send(_client(tmp_path, handler))
    assert str(exc_info.value) == "malformed reply from the model API"


def test_default_backoff_cannot_overflow_on_a_very_long_retry_loop() -> None:
    # float(2 ** 1024) raises OverflowError, which would escape send() as a non-LLMError.
    assert llm_module._compute_backoff_seconds(1025, None) == 10.0
    assert llm_module._compute_backoff_seconds(10**6, None) == 10.0
    assert llm_module._compute_backoff_seconds(1, None) == 1.0


@pytest.mark.parametrize(
    ("raw_value", "expected_sleep"),
    [
        ("٣".encode(), 1.0),  # an Arabic-Indic digit: str.isdigit() is true, HTTP says ASCII only
        (b" 3 ", 3.0),  # whitespace padding is allowed around the number
        (b"+5", 1.0),
        (b"3 4", 1.0),
    ],
    ids=["unicode-digit", "padded", "plus-sign", "two-numbers"],
)
def test_retry_after_raw_header_bytes(
    tmp_path: Path, raw_value: bytes, expected_sleep: float
) -> None:
    # httpx cannot build a str header value with a non-ASCII digit, so pass the raw bytes.
    sleeps: list[float] = []
    handler, _ = _scripted(
        [lambda: httpx.Response(429, headers=[(b"Retry-After", raw_value)]), _ok()]
    )
    _send(_client(tmp_path, handler, sleeps))
    assert sleeps == [expected_sleep]


@pytest.mark.parametrize("content_length", ["abc", "-1", "9" * 5000, ""])
def test_unusable_content_length_header_falls_back_to_counting_bytes(
    tmp_path: Path, content_length: str
) -> None:
    handler, _ = _scripted(
        [
            lambda: httpx.Response(
                200, content=_VALID_BODY, headers={"Content-Length": content_length}
            )
        ]
    )
    assert _send(_client(tmp_path, handler)).text == "hi"


def _reply_with_message(message: Any) -> Callable[[], httpx.Response]:
    """A 200 reply whose choices[0].message is *message* (ensure_ascii keeps surrogates legal)."""
    body = json.dumps({"choices": [{"message": message}]}).encode()
    return lambda: httpx.Response(200, content=body)


def _call(**overrides: Any) -> dict[str, Any]:
    call: dict[str, Any] = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "search_documents", "arguments": "{}"},
    }
    for key, value in overrides.items():
        if key in ("name", "arguments"):
            call["function"][key] = value
        else:
            call[key] = value
    return call


@pytest.mark.parametrize(
    "message",
    [
        {"content": None, "tool_calls": [_call(id="   ")]},
        {"content": None, "tool_calls": [_call(id="")]},
        {"content": None, "tool_calls": [_call(id=5)]},
        {"content": None, "tool_calls": [_call(id="x" * 257)]},
        {"content": None, "tool_calls": [_call(id="a\ud800")]},  # a lone surrogate
        {"content": None, "tool_calls": [_call(name="  ")]},
        {"content": None, "tool_calls": [_call(name=7)]},
        {"content": None, "tool_calls": [_call(name="n" * 257)]},
        {"content": None, "tool_calls": [_call(name="n\udc00")]},
        {"content": None, "tool_calls": [{"id": "c", "function": {"name": "n"}}]},  # no arguments
        {"content": None, "tool_calls": "not a list"},
        {"content": None, "tool_calls": [5]},
        {"content": None, "tool_calls": [{"id": "c", "function": "not a dict"}]},
        {"content": None, "tool_calls": [{"id": "c"}]},
        "not a dict",
    ],
    ids=[
        "id-blank",
        "id-empty",
        "id-not-str",
        "id-too-long",
        "id-surrogate",
        "name-blank",
        "name-not-str",
        "name-too-long",
        "name-surrogate",
        "no-arguments-key",
        "tool-calls-not-list",
        "call-not-dict",
        "function-not-dict",
        "no-function",
        "message-not-dict",
    ],
)
def test_reply_parser_guards_reject_malformed_tool_calls(tmp_path: Path, message: Any) -> None:
    handler, seen = _scripted([_reply_with_message(message)])
    with pytest.raises(APIError) as exc_info:
        _send(_client(tmp_path, handler))
    assert str(exc_info.value) == "malformed reply from the model API"
    assert len(seen) == 1  # a malformed reply is not retried


def test_ids_that_differ_only_by_lone_surrogates_are_rejected_not_replayed(tmp_path: Path) -> None:
    # Both would become "a?" when the history is replayed: duplicate ids on every later request.
    message = {"content": None, "tool_calls": [_call(id="a\ud800"), _call(id="a\udc00")]}
    handler, _ = _scripted([_reply_with_message(message)])
    with pytest.raises(APIError, match="malformed reply"):
        _send(_client(tmp_path, handler))


def test_nan_and_infinity_are_not_valid_json_in_tool_arguments(tmp_path: Path) -> None:
    # Kept as the raw string (so the registry reports InvalidArgumentsError) instead of becoming a
    # dict that json.dumps would write back as a bare NaN on the next request.
    message = {"content": None, "tool_calls": [_call(arguments='{"limit": NaN}')]}
    handler, _ = _scripted([_reply_with_message(message)])
    assert _send(_client(tmp_path, handler)).tool_requests[0].arguments == '{"limit": NaN}'


def test_nan_in_the_reply_body_is_a_malformed_reply(tmp_path: Path) -> None:
    body = b'{"choices": [{"message": {"content": "x"}}], "usage": NaN}'
    handler, _ = _scripted([lambda: httpx.Response(200, content=body)])
    with pytest.raises(APIError, match="malformed reply"):
        _send(_client(tmp_path, handler))


def test_id_at_the_length_limit_is_accepted(tmp_path: Path) -> None:
    message = {"content": None, "tool_calls": [_call(id="x" * 256)]}
    handler, _ = _scripted([_reply_with_message(message)])
    assert _send(_client(tmp_path, handler)).tool_requests[0].id == "x" * 256


def test_tool_request_construction_failure_cannot_escape_as_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise ValueError("a future ToolRequest check")

    monkeypatch.setattr(llm_module, "ToolRequest", refuse)
    handler, _ = _scripted([_reply_with_message({"content": None, "tool_calls": [_call()]})])
    with pytest.raises(APIError) as exc_info:
        _send(_client(tmp_path, handler))
    assert str(exc_info.value) == "malformed reply from the model API"
    assert exc_info.value.__context__ is None


def _signed_call(extra_content: Any = None) -> dict[str, Any]:
    call: dict[str, Any] = {
        "id": "call-1",
        "type": "function",
        "function": {"name": "search_documents", "arguments": '{"query": "q"}'},
    }
    if extra_content is not None:
        call["extra_content"] = extra_content
    return call


def _replayed_call(tmp_path: Path, call: dict[str, Any]) -> dict[str, Any]:
    """Receive *call* from the model, replay it with its result, and return what was sent."""
    handler, seen = _scripted([lambda: _ok_reply(content=None, tool_calls=[call]), _ok()])
    client = _client(tmp_path, handler)
    requests = _send(client).tool_requests
    client.send(
        [
            Message(role="user", content="q"),
            Message(role="assistant", content="", tool_requests=requests),
            Message(role="tool", content="r", tool_call_id="call-1"),
        ],
        [],
        "",
    )
    sent: dict[str, Any] = json.loads(seen[1].content)["messages"][1]["tool_calls"][0]
    return sent


def test_thought_signature_is_replayed_unchanged(tmp_path: Path) -> None:
    extra = {"google": {"thought_signature": "c2ln+bmF0/dXJl=="}}
    assert _replayed_call(tmp_path, _signed_call(extra))["extra_content"] == extra


def test_only_the_thought_signature_is_replayed(tmp_path: Path) -> None:
    extra = {"google": {"thought_signature": "abc", "other": 1}, "vendor": "x"}
    sent = _replayed_call(tmp_path, _signed_call(extra))
    assert sent["extra_content"] == {"google": {"thought_signature": "abc"}}


@pytest.mark.parametrize(
    "extra",
    [
        None,
        "text",
        [],
        {"google": None},
        {"google": "text"},
        {"google": {}},
        {"google": {"thought_signature": 5}},
        {"google": {"thought_signature": ""}},
        {"google": {"thought_signature": "\ud800"}},
    ],
)
def test_reply_without_a_usable_signature_replays_no_extra_content(
    tmp_path: Path, extra: Any
) -> None:
    # httpx cannot build a JSON body holding a lone surrogate, so send that case as raw bytes.
    call = _signed_call(extra)
    body = json.dumps({"choices": [{"message": {"content": None, "tool_calls": [call]}}]})
    handler, _seen = _scripted([lambda: httpx.Response(200, content=body.encode("ascii"))])
    requests = _send(_client(tmp_path, handler)).tool_requests
    assert requests[0].thought_signature is None
    replay, seen = _scripted([_ok()])
    _client(tmp_path, replay).send(
        [
            Message(role="user", content="q"),
            Message(role="assistant", content="", tool_requests=requests),
            Message(role="tool", content="r", tool_call_id="call-1"),
        ],
        [],
        "",
    )
    sent = json.loads(seen[0].content)["messages"][1]["tool_calls"][0]
    assert set(sent) == {"id", "type", "function"}
