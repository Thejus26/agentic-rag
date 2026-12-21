"""Tests for agentic_rag.ingest.chunker."""

from __future__ import annotations

import hashlib
import math

import pytest

from agentic_rag.ingest.chunker import chunk_text, make_chunk_id


def test_exact_boundaries_and_overlap() -> None:
    text = "abcdefghijklmnopqrstuvwxy"  # 25 chars
    chunks = chunk_text(text, source="doc.txt", page=None, chunk_size=10, overlap=3)
    assert [c.text for c in chunks] == [
        "abcdefghij",
        "hijklmnopq",
        "opqrstuvwx",
        "vwxy",
    ]
    assert [c.index for c in chunks] == [0, 1, 2, 3]


def test_other_size_overlap_pairs() -> None:
    chunks_zero = chunk_text("abcdefghij", source="doc.txt", page=1, chunk_size=5, overlap=0)
    assert [c.text for c in chunks_zero] == ["abcde", "fghij"]

    chunks_high = chunk_text("abcdef", source="doc.txt", page=1, chunk_size=4, overlap=3)
    assert [c.text for c in chunks_high] == ["abcd", "bcde", "cdef"]


def test_overlap_zero_reconstructs_original() -> None:
    # No spaces, so strip() changes nothing and the windows must join back to the input.
    no_space = "abcdefghijklmnopqrstuvwxyz"
    disjoint = chunk_text(no_space, source="doc.txt", page=None, chunk_size=6, overlap=0)
    assert "".join(c.text for c in disjoint) == no_space


def test_overlap_tail_equals_next_head() -> None:
    text = "abcdefghijklmnopqrstuvwxy"
    chunks = chunk_text(text, source="doc.txt", page=None, chunk_size=10, overlap=3)
    for current, following in zip(chunks, chunks[1:], strict=False):
        assert current.text[-3:] == following.text[:3]


def test_no_trailing_window_inside_previous_overlap() -> None:
    # Starts would be 0, 7, 14, 21, but the window at 14 already reaches the end.
    text = "abcdefghijklmnopqrstuvwx"  # 24 chars
    chunks = chunk_text(text, source="doc.txt", page=None, chunk_size=10, overlap=3)
    assert len(chunks) == 3
    assert chunks[-1].text == text[14:]


def test_boundary_lengths_around_chunk_size() -> None:
    shorter = chunk_text("abc", source="doc.txt", page=1, chunk_size=5, overlap=2)
    assert [c.text for c in shorter] == ["abc"]

    exact = chunk_text("abcde", source="doc.txt", page=1, chunk_size=5, overlap=2)
    assert [c.text for c in exact] == ["abcde"]

    one_over = chunk_text("abcdef", source="doc.txt", page=1, chunk_size=5, overlap=2)
    assert [c.text for c in one_over] == ["abcde", "def"]


def test_text_shorter_than_overlap() -> None:
    chunks = chunk_text("ab", source="doc.txt", page=None, chunk_size=10, overlap=5)
    assert [c.text for c in chunks] == ["ab"]


def test_whitespace_only_and_empty_give_empty_list() -> None:
    assert chunk_text("", source="doc.txt", page=None, chunk_size=10, overlap=2) == []
    assert chunk_text("   \t  ", source="doc.txt", page=1, chunk_size=10, overlap=2) == []
    assert chunk_text("\n\n\n\n", source="doc.txt", page=1, chunk_size=2, overlap=1) == []


def test_stripping_edges_and_preserving_interior_whitespace() -> None:
    chunks = chunk_text("  hello   world  ", source="doc.txt", page=None, chunk_size=50, overlap=0)
    assert len(chunks) == 1
    assert chunks[0].text == "hello   world"


def test_whitespace_window_in_middle_keeps_window_index() -> None:
    # size=4, overlap=0 -> windows: "aaaa", "    ", "bbbb"
    text = "aaaa    bbbb"
    chunks = chunk_text(text, source="doc.txt", page=1, chunk_size=4, overlap=0)
    assert [c.text for c in chunks] == ["aaaa", "bbbb"]
    assert [c.index for c in chunks] == [0, 2]


def test_long_text_no_spaces_exact_structure() -> None:
    # No wall-clock assertion (flaky); exact structure over 200k characters instead.
    text = "x" * 200_000
    chunks = chunk_text(text, source="big.txt", page=None, chunk_size=1000, overlap=200)
    assert len(chunks) == 250
    assert [c.index for c in chunks] == list(range(250))
    assert all(len(c.text) == 1000 for c in chunks[:-1])
    # Window 249 starts at 249 * 800 = 199200 and runs to the end.
    assert len(chunks[-1].text) == 200_000 - 249 * 800


def test_non_ascii_and_emoji_code_points() -> None:
    text = "héllo 🌍🚀 café"  # 13 code points
    chunks = chunk_text(text, source="uni.txt", page=1, chunk_size=5, overlap=2)
    # Starts 0, 3, 6, 9: every window is a whole number of code points.
    assert [c.text for c in chunks] == ["héllo", "lo 🌍🚀", "🌍🚀 ca", "café"]


def test_start_index_continues_numbering() -> None:
    chunks = chunk_text(
        "abcdefgh", source="doc.txt", page=2, chunk_size=4, overlap=0, start_index=5
    )
    assert [c.index for c in chunks] == [5, 6]


def test_make_chunk_id_properties() -> None:
    id1 = make_chunk_id("a.txt", 1, 0)
    id2 = make_chunk_id("a.txt", 1, 0)
    assert id1 == id2
    assert len(id1) == 32
    assert all(ch in "0123456789abcdef" for ch in id1)

    # Known-value check
    expected = hashlib.sha256(b"a.txt\x001\x000").hexdigest()[:32]
    assert id1 == expected

    # Different source, page, index, and None vs int
    assert id1 != make_chunk_id("b.txt", 1, 0)
    assert id1 != make_chunk_id("a.txt", 2, 0)
    assert id1 != make_chunk_id("a.txt", 1, 1)
    assert id1 != make_chunk_id("a.txt", None, 0)

    # Unambiguity edge case
    assert make_chunk_id("a", 1, 2) != make_chunk_id("a1", None, 2)
    # Adversarial pair that embeds the separator itself in the source.
    assert make_chunk_id("a\x001", 2, 3) != make_chunk_id("a", 1, 3)

    # Thousands of generated combinations are unique
    ids = {
        make_chunk_id(f"dir/file_{s}.txt", p, i)
        for s in range(10)
        for p in (None, 1, 2, 3)
        for i in range(50)
    }
    assert len(ids) == 10 * 4 * 50


def test_make_chunk_id_accepts_lone_surrogate_in_source() -> None:
    chunk_id = make_chunk_id("a\udcff.txt", None, 0)
    assert len(chunk_id) == 32
    # Normal sources keep their pre-existing IDs.
    assert make_chunk_id("a.txt", 1, 0) == hashlib.sha256(b"a.txt\x001\x000").hexdigest()[:32]


def test_chunks_carry_source_page_and_matching_id() -> None:
    chunks = chunk_text(
        "abcdefghijklmnop", source="dir/doc.txt", page=3, chunk_size=6, overlap=2, start_index=4
    )
    assert chunks
    for c in chunks:
        assert c.source == "dir/doc.txt"
        assert c.page == 3
        assert c.id == make_chunk_id("dir/doc.txt", 3, c.index)


def test_same_text_on_other_page_or_source_gets_different_ids() -> None:
    def ids(source: str, page: int | None) -> set[str]:
        chunks = chunk_text("abcdefghijklmnop", source=source, page=page, chunk_size=6, overlap=2)
        return {c.id for c in chunks}

    base = ids("a.txt", 1)
    assert base == ids("a.txt", 1)
    assert base.isdisjoint(ids("a.txt", 2))
    assert base.isdisjoint(ids("a.txt", None))
    assert base.isdisjoint(ids("b.txt", 1))


def test_output_size_bound() -> None:
    text = "a" * 137
    chunk_size = 11
    overlap = 4
    chunks = chunk_text(text, source="doc.txt", page=None, chunk_size=chunk_size, overlap=overlap)
    assert len(chunks) <= math.ceil(len(text) / (chunk_size - overlap))


@pytest.mark.parametrize("text", ["hello", "", "   \n"])
@pytest.mark.parametrize(
    ("chunk_size", "overlap", "start_index", "message"),
    [
        (0, 0, 0, "chunk_size"),
        (-1, 0, 0, "chunk_size"),
        (5, -1, 0, "overlap"),
        (5, 5, 0, "overlap"),
        (5, 6, 0, "overlap"),
        (5, 2, -1, "start_index"),
    ],
)
def test_invalid_chunker_arguments_raise_value_error(
    text: str, chunk_size: int, overlap: int, start_index: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        chunk_text(
            text,
            source="doc.txt",
            page=None,
            chunk_size=chunk_size,
            overlap=overlap,
            start_index=start_index,
        )


@pytest.mark.parametrize(
    ("source", "page"),
    [
        ("", None),
        ("/abs/path.txt", None),
        ("../escape.txt", None),
        ("doc.txt", 0),
        ("doc.txt", -1),
    ],
)
@pytest.mark.parametrize("text", ["hello", "", "   \n"])
def test_invalid_source_or_page_raises_value_error(
    text: str, source: str, page: int | None
) -> None:
    # Blank text must not hide a bad source or page.
    with pytest.raises(ValueError):
        chunk_text(text, source=source, page=page, chunk_size=10, overlap=0)


def test_determinism_and_input_unchanged() -> None:
    text = "deterministic test string"
    original = text
    first = chunk_text(text, source="doc.txt", page=1, chunk_size=8, overlap=2)
    second = chunk_text(text, source="doc.txt", page=1, chunk_size=8, overlap=2)
    assert text == original
    assert first == second
