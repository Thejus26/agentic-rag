"""Tests for agentic_rag.logtext.safe_log_text."""

from __future__ import annotations

import logging
import sys
import unicodedata

import pytest

from agentic_rag.logtext import DEFAULT_LOG_CHARS, safe_log_text


def test_single_line_prevents_log_forging() -> None:
    result = safe_log_text("a.txt\nERROR forged\r\nnext")
    assert "\n" not in result
    assert "\r" not in result
    assert result == "a.txt ERROR forged next"


def test_control_and_format_chars_removed() -> None:
    result = safe_log_text("query\x00 \x1b[31mred\u202e")
    assert result == "query [31mred"
    for ch in result:
        assert unicodedata.category(ch) not in ("Cc", "Cf")


def test_unicode_line_and_paragraph_separators_replaced() -> None:
    result = safe_log_text("line1\u2028line2\u2029line3")
    assert result == "line1 line2 line3"


def test_truncation_and_short_text() -> None:
    assert safe_log_text("short", max_chars=10) == "short"
    assert safe_log_text("exact10chr", max_chars=10) == "exact10chr"
    result = safe_log_text("a" * 20, max_chars=10)
    assert len(result) == 10
    assert result == "aaaaaaa..."


def test_non_string_values() -> None:
    assert safe_log_text(None) == "None"
    assert safe_log_text(42) == "42"
    assert safe_log_text(b"x") == "b'x'"
    assert safe_log_text([1, 2]) == "[1, 2]"


def test_unprintable_objects_never_raise() -> None:
    class RaisingStr:
        def __str__(self) -> str:
            raise RuntimeError("boom")

    class NonStrReturn:
        def __str__(self) -> str:
            return 123  # type: ignore[return-value]

    assert safe_log_text(RaisingStr()) == "<unprintable>"
    assert safe_log_text(NonStrReturn()) == "<unprintable>"


def test_default_max_chars_and_whitespace_collapse() -> None:
    assert DEFAULT_LOG_CHARS == 80
    result = safe_log_text("  a\t\tb\n\n  c  ")
    assert result == "a b c"
    long_res = safe_log_text("x" * 100)
    assert len(long_res) == 80
    assert long_res.endswith("...")


def test_unusual_max_chars_never_raises() -> None:
    assert safe_log_text("abcdef", max_chars=0) == ""
    assert safe_log_text("abcdef", max_chars=-5) == ""
    assert safe_log_text("abcdef", max_chars=1) == "."
    assert safe_log_text("abcdef", max_chars=2) == ".."
    assert safe_log_text("abcdef", max_chars=3) == "..."
    # First length where some text is actually kept.
    assert safe_log_text("abcdef", max_chars=4) == "a..."
    assert safe_log_text("abcdef", max_chars=5) == "ab..."
    assert safe_log_text("abcdef", max_chars=6) == "abcdef"


def test_lone_surrogate_removed() -> None:
    # A lone surrogate cannot be encoded as UTF-8, so a log handler would drop the line.
    assert safe_log_text("a\ud800b") == "ab"
    safe_log_text("a\ud800b").encode("utf-8")


def test_every_code_point_sweep_leaves_no_forbidden_category() -> None:
    block = 10_000
    for start in range(0, sys.maxunicode + 1, block):
        chars = "".join(chr(cp) for cp in range(start, min(start + block, sys.maxunicode + 1)))
        result = safe_log_text("x" + chars + "x", max_chars=10**6)
        bad = [ch for ch in result if unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Zl", "Zp")]
        assert bad == [], f"forbidden character after block starting {start:#x}"
        assert "\n" not in result
        assert "\r" not in result


def test_forged_name_logs_as_a_single_line(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("agentic_rag.tests.logtext")
    with caplog.at_level(logging.INFO, logger=logger.name):
        logger.info("skipping doc=%s", safe_log_text("a.txt\nERROR forged"))
    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert message == "skipping doc=a.txt ERROR forged"
    assert "\n" not in message
