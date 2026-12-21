"""Text cleaning and bounded truncation for untrusted document and tool text."""

from __future__ import annotations

import re
import unicodedata

TRUNCATION_MARKER_TEMPLATE = "\n... [truncated, {n} more characters]"

_HORIZONTAL_WS_RE = re.compile(r"[ \t]+")
_TRAILING_SPACE_RE = re.compile(r"(?m) +$")
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")
_REMOVABLE_CATEGORIES = frozenset({"Cc", "Cf", "Cs"})


def clean_text(text: str, max_chars: int) -> str:
    """Clean untrusted text and truncate it to at most ``max_chars`` characters.

    Normalises line endings, strips control/format/surrogate characters (while
    preserving ``\\n`` and ``\\t``), collapses horizontal whitespace, trims
    trailing spaces per line, caps consecutive newlines at two, and strips
    leading/trailing whitespace. If the cleaned text exceeds ``max_chars``,
    it is cut and ``TRUNCATION_MARKER_TEMPLATE`` is appended.
    """
    if max_chars < 1:
        raise ValueError(f"max_chars must be >= 1, got {max_chars}")

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")

    # Classify only distinct characters so 1 MB inputs translate in a single C pass.
    remove_map: dict[int, None] = {
        ord(ch): None
        for ch in set(normalized)
        if ch not in ("\n", "\t") and unicodedata.category(ch) in _REMOVABLE_CATEGORIES
    }
    if remove_map:
        normalized = normalized.translate(remove_map)

    normalized = _HORIZONTAL_WS_RE.sub(" ", normalized)
    normalized = _TRAILING_SPACE_RE.sub("", normalized)
    normalized = _EXCESS_NEWLINES_RE.sub("\n\n", normalized)
    cleaned = normalized.strip()

    if len(cleaned) > max_chars:
        remainder = len(cleaned) - max_chars
        return cleaned[:max_chars] + TRUNCATION_MARKER_TEMPLATE.format(n=remainder)

    return cleaned
