"""Tests for agentic_rag.models."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from agentic_rag.models import (
    Chunk,
    Citation,
    LLMResponse,
    Message,
    SearchHit,
    ToolRequest,
    ToolResult,
    ToolSchema,
)


def test_tool_request_and_schema_validation() -> None:
    req = ToolRequest(id="call_1", name="search_documents", arguments={"query": "budget"})
    assert req.id == "call_1"

    with pytest.raises(ValueError, match="id"):
        ToolRequest(id="", name="search_documents", arguments={})

    schema = ToolSchema(
        name="search_documents",
        description="Search corpus",
        parameters={"type": "object"},
    )
    assert schema.name == "search_documents"

    with pytest.raises(ValueError, match="name"):
        ToolSchema(name="", description="Search", parameters={})


def test_message_builders_and_validation() -> None:
    user_msg = Message.user("hello")
    assert user_msg.role == "user"
    assert user_msg.content == "hello"

    with pytest.raises(ValueError, match="content must not be empty"):
        Message.user("")

    req = ToolRequest(id="call_1", name="search", arguments={"q": "x"})
    asst_with_tools = Message.assistant("", tool_requests=(req,))
    assert asst_with_tools.role == "assistant"
    assert asst_with_tools.tool_requests == (req,)

    asst_text = Message.assistant("answer")
    assert asst_text.content == "answer"

    with pytest.raises(ValueError, match="content must not be empty"):
        Message.assistant("")

    res = ToolResult(tool_call_id="call_1", content="hit", is_error=False)
    tool_msg = Message.tool(res)
    assert tool_msg.role == "tool"
    assert tool_msg.tool_call_id == "call_1"
    assert tool_msg.content == "hit"


@pytest.mark.parametrize("call_id", [None, ""])
def test_tool_message_requires_a_call_id(call_id: str | None) -> None:
    with pytest.raises(ValueError, match="tool_call_id"):
        Message(role="tool", content="result", tool_call_id=call_id)


def test_llm_response_is_final() -> None:
    assert LLMResponse(text="done").is_final is True
    req = ToolRequest(id="call_1", name="search", arguments={})
    assert LLMResponse(text="", tool_requests=(req,)).is_final is False


def test_chunk_and_search_hit_validation() -> None:
    chunk = Chunk(id="c1", source="notes/budget.txt", page=1, index=0, text="Q2 budget")
    hit = SearchHit(chunk=chunk, score=0.95)
    assert hit.chunk == chunk
    assert hit.score == 0.95

    with pytest.raises(ValueError, match="id"):
        Chunk(id="", source="a.txt", page=None, index=0, text="hi")
    with pytest.raises(ValueError, match="text"):
        Chunk(id="c1", source="a.txt", page=None, index=0, text="")
    with pytest.raises(ValueError, match="index"):
        Chunk(id="c1", source="a.txt", page=None, index=-1, text="hi")
    with pytest.raises(ValueError, match="page"):
        Chunk(id="c1", source="a.txt", page=0, index=0, text="hi")


@pytest.mark.parametrize(
    "bad_source",
    [
        "",
        "/etc/passwd",
        "C:\\secret\\file.txt",
        "\\\\server\\share\\file.txt",
        "../outside.txt",
        "sub/../../outside.txt",
        "\\foo",
        "\\Users\\x\\secret.txt",
        "C:foo",
        "D:/x",
        ".",
        "a/./..",
        " ",
    ],
)
def test_chunk_and_citation_reject_invalid_sources(bad_source: str) -> None:
    with pytest.raises(ValueError):
        Chunk(id="c1", source=bad_source, page=None, index=0, text="hi")
    with pytest.raises(ValueError):
        Citation(source=bad_source, page=None, chunk_id="c1")


@pytest.mark.parametrize(
    "good_source", ["a.txt", "archive/old-notes.txt", "dir\\file.txt", "./a.txt"]
)
def test_chunk_and_citation_accept_relative_sources(good_source: str) -> None:
    Chunk(id="c1", source=good_source, page=None, index=0, text="hi")
    Citation(source=good_source, page=None, chunk_id="c1")


def test_equality_of_every_type() -> None:
    req = ToolRequest(id="c1", name="search", arguments={"q": "x"})
    same_req = ToolRequest(id="c1", name="search", arguments={"q": "x"})
    assert req == same_req
    assert req != ToolRequest(id="c2", name="search", arguments={"q": "x"})

    assert ToolResult("c1", "ok") == ToolResult("c1", "ok", is_error=False)
    assert ToolResult("c1", "ok") != ToolResult("c1", "ok", is_error=True)

    schema = ToolSchema(name="s", description="d", parameters={"type": "object"})
    assert schema == ToolSchema(name="s", description="d", parameters={"type": "object"})

    assert Message.user("hi") == Message.user("hi")
    assert Message.user("hi") != Message.user("bye")
    assert Message.assistant("", tool_requests=(req,)) == Message.assistant(
        "", tool_requests=(same_req,)
    )

    assert LLMResponse(text="a") == LLMResponse(text="a")
    assert LLMResponse(text="a") != LLMResponse(text="b")

    chunk = Chunk(id="c1", source="a.txt", page=None, index=0, text="hi")
    assert chunk == Chunk(id="c1", source="a.txt", page=None, index=0, text="hi")
    assert SearchHit(chunk=chunk, score=0.5) == SearchHit(chunk=chunk, score=0.5)
    assert SearchHit(chunk=chunk, score=0.5) != SearchHit(chunk=chunk, score=0.6)


def test_citation_equality() -> None:
    c1 = Citation(source="archive/old-notes.txt", page=None, chunk_id="c1")
    c2 = Citation(source="archive/old-notes.txt", page=None, chunk_id="c1")
    assert c1 == c2


def test_all_models_are_frozen() -> None:
    req = ToolRequest(id="c1", name="search", arguments={})
    chunk = Chunk(id="c1", source="a.txt", page=None, index=0, text="hi")
    instances: list[tuple[object, str]] = [
        (req, "name"),
        (ToolResult("c1", "ok"), "content"),
        (ToolSchema(name="s", description="d", parameters={}), "name"),
        (Message.user("hi"), "content"),
        (LLMResponse(text="a"), "text"),
        (chunk, "text"),
        (SearchHit(chunk=chunk, score=0.5), "score"),
        (Citation(source="a.txt", page=None, chunk_id="c1"), "source"),
    ]
    for instance, attr in instances:
        with pytest.raises(FrozenInstanceError):
            setattr(instance, attr, "changed")


def test_tool_call_id_must_not_be_blank() -> None:
    with pytest.raises(ValueError, match="tool_call_id"):
        Message(role="tool", content="result", tool_call_id="   ")


def test_message_role_is_checked_at_runtime() -> None:
    with pytest.raises(ValueError, match="role"):
        Message(role="system", content="x")  # type: ignore[arg-type]


@pytest.mark.parametrize("role", ["user", "tool"])
def test_only_an_assistant_message_can_carry_tool_requests(role: str) -> None:
    request = ToolRequest(id="c1", name="search", arguments={})
    with pytest.raises(ValueError, match="tool_requests"):
        Message(
            role=role,  # type: ignore[arg-type]
            content="x",
            tool_requests=(request,),
            tool_call_id="c1" if role == "tool" else None,
        )


def test_tool_request_id_must_not_be_blank() -> None:
    with pytest.raises(ValueError, match="id must not be empty"):
        ToolRequest(id="   ", name="search", arguments={})


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_only_a_tool_message_can_carry_a_tool_call_id(role: str) -> None:
    with pytest.raises(ValueError, match="tool_call_id"):
        Message(role=role, content="x", tool_call_id="c1")  # type: ignore[arg-type]
