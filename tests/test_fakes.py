"""Tests for tests.fakes test doubles and history assertions."""

from __future__ import annotations

import hashlib
import math

import pytest

from agentic_rag.models import Message, ToolRequest, ToolResult, ToolSchema
from tests.fakes import FakeEmbedder, FakeLLM, assert_history_valid, final, tool_call, tool_calls


def test_fake_llm_script_order_and_snapshot() -> None:
    resp1 = tool_call("search_documents", {"query": "budget"})
    resp2 = final("Done.")
    llm = FakeLLM([resp1, resp2])

    msgs = [Message.user("What is the budget?")]
    schema = ToolSchema(name="search_documents", description="Search", parameters={})

    assert llm.send(msgs, [schema], "sys") == resp1
    msgs.append(Message.assistant("", tool_requests=resp1.tool_requests))
    assert llm.send(msgs, [schema], "sys") == resp2

    assert len(llm.calls) == 2
    assert len(llm.calls[0][0]) == 1
    assert len(llm.calls[1][0]) == 2
    # Each call records its own messages (as a tuple), tools and system prompt.
    assert llm.calls[0][0] == (Message.user("What is the budget?"),)
    assert llm.calls[0][1] == (schema,)
    assert llm.calls[0][2] == "sys"
    assert llm.calls[1][2] == "sys"


def test_fake_llm_exhausted_and_scripted_exception() -> None:
    llm = FakeLLM([RuntimeError("boom")])
    with pytest.raises(RuntimeError, match="boom"):
        llm.send([Message.user("hi")], [], "sys")
    with pytest.raises(AssertionError, match="FakeLLM script exhausted"):
        llm.send([Message.user("hi")], [], "sys")


def test_fake_llm_remaining_counts_unused_replies() -> None:
    llm = FakeLLM([final("one"), final("two")])
    assert llm.remaining == 2
    llm.send([Message.user("hi")], [], "sys")
    assert llm.remaining == 1
    llm.send([Message.user("hi")], [], "sys")
    assert llm.remaining == 0


def test_builders_ids_and_tool_calls() -> None:
    r1 = tool_call("a", {})
    r2 = tool_call("b", {}, id="custom_id")
    # The autouse fixture in conftest.py restarts the counter for every test.
    assert r1.tool_requests[0].id == "call_1"
    assert r2.tool_requests[0].id == "custom_id"
    assert tool_call("c", {}).tool_requests[0].id == "call_2"
    assert tool_call("d", {}).tool_requests[0].id == "call_3"

    multi = tool_calls(
        ToolRequest(id="x1", name="a", arguments={}),
        ToolRequest(id="x2", name="b", arguments={}),
        text="thinking",
    )
    assert len(multi.tool_requests) == 2
    assert multi.text == "thinking"


def test_call_ids_restart_in_every_test() -> None:
    # Same assertion as test_builders_ids_and_tool_calls: ids never depend on test order.
    assert tool_call("a", {}).tool_requests[0].id == "call_1"


def _bucket(token: str, dimension: int = 64) -> int:
    """Bucket a token lands in (same recipe as FakeEmbedder, so a collision is visible)."""
    return int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest()[:8], "big") % dimension


def test_fake_embedder_words_used_for_ranking_do_not_collide() -> None:
    # Two different words can share a bucket (spec section 9). The ranking test below only works
    # because these words do not, at dimension 64. If it fails after a change, check this first.
    words = ["q2", "budget", "allocation", "offsite", "retreat"]
    assert len({_bucket(w) for w in words}) == len(words)


def test_fake_embedder_hash_is_stable_across_processes() -> None:
    # Pinned values: Python's per-process hash() would change them from run to run.
    assert _bucket("budget") == 20
    vec = FakeEmbedder(dimension=64).embed(["budget"])[0]
    assert vec[20] == 1.0
    assert sum(1 for x in vec if x != 0.0) == 1


def test_fake_embedder_rejects_bad_dimension() -> None:
    with pytest.raises(ValueError, match="dimension"):
        FakeEmbedder(dimension=0)


def test_fake_embedder_records_every_call() -> None:
    embedder = FakeEmbedder()
    embedder.embed(["a b", "c"])
    embedder.embed(["d"])
    assert embedder.calls == [("a b", "c"), ("d",)]


def test_fake_embedder_determinism_unit_length_zero_and_ranking() -> None:
    embedder = FakeEmbedder(dimension=64)
    vecs = embedder.embed(["Q2 budget", "Q2 budget allocation", "offsite retreat"])
    assert len(embedder.calls) == 1
    assert vecs[0] == embedder.embed(["Q2 budget"])[0]
    for vec in vecs:
        assert math.isclose(math.sqrt(sum(x * x for x in vec)), 1.0, rel_tol=1e-6)

    budget_score = sum(a * b for a, b in zip(vecs[0], vecs[1], strict=True))
    offsite_score = sum(a * b for a, b in zip(vecs[0], vecs[2], strict=True))
    assert budget_score > offsite_score

    zero_vecs = embedder.embed(["", "   ...  "])
    assert zero_vecs == [[0.0] * 64, [0.0] * 64]


def test_assert_history_valid_accepts_valid_history() -> None:
    req = ToolRequest(id="c1", name="search", arguments={})
    history = [
        Message.user("hi"),
        Message.assistant("", tool_requests=(req,)),
        Message.tool(ToolResult(tool_call_id="c1", content="ok")),
        Message.assistant("answer"),
    ]
    assert_history_valid(history)


def test_assert_history_valid_rejects_unknown_result_id() -> None:
    history = [
        Message.user("hi"),
        Message.tool(ToolResult(tool_call_id="missing_id", content="ok")),
    ]
    with pytest.raises(AssertionError, match="missing_id"):
        assert_history_valid(history)


def test_assert_history_valid_rejects_unanswered_request_before_message_and_at_end() -> None:
    req = ToolRequest(id="c_unanswered", name="search", arguments={})
    with pytest.raises(AssertionError, match="c_unanswered"):
        assert_history_valid([Message.user("hi"), Message.assistant("", tool_requests=(req,))])
    with pytest.raises(AssertionError, match="c_unanswered"):
        assert_history_valid(
            [
                Message.user("hi"),
                Message.assistant("", tool_requests=(req,)),
                Message.user("next"),
            ]
        )


def test_assert_history_valid_rejects_out_of_order_results() -> None:
    r1 = ToolRequest(id="c1", name="a", arguments={})
    r2 = ToolRequest(id="c2", name="b", arguments={})
    history = [
        Message.user("hi"),
        Message.assistant("", tool_requests=(r1, r2)),
        Message.tool(ToolResult(tool_call_id="c2", content="2")),
        Message.tool(ToolResult(tool_call_id="c1", content="1")),
    ]
    with pytest.raises(AssertionError, match="c2"):
        assert_history_valid(history)


def test_assert_history_valid_rejects_duplicate_answer_and_duplicate_request() -> None:
    r1 = ToolRequest(id="c_dup", name="a", arguments={})
    with pytest.raises(AssertionError, match="c_dup"):
        assert_history_valid(
            [
                Message.user("hi"),
                Message.assistant("", tool_requests=(r1,)),
                Message.tool(ToolResult(tool_call_id="c_dup", content="1")),
                Message.tool(ToolResult(tool_call_id="c_dup", content="2")),
            ]
        )

    r2 = ToolRequest(id="c_same", name="b", arguments={})
    with pytest.raises(AssertionError, match="c_same"):
        assert_history_valid(
            [
                Message.user("hi"),
                Message.assistant("", tool_requests=(r2, r2)),
            ]
        )


def test_assert_history_valid_rejects_tool_message_first() -> None:
    with pytest.raises(AssertionError, match="c_first"):
        assert_history_valid([Message.tool(ToolResult(tool_call_id="c_first", content="ok"))])
