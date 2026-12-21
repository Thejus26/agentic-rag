"""Single-line, bounded log sanitization for untrusted values."""

from __future__ import annotations

import re
import unicodedata

DEFAULT_LOG_CHARS = 80

_SPACES_RE = re.compile(r" +")


def safe_log_text(value: object, max_chars: int = DEFAULT_LOG_CHARS) -> str:
    """Return a single-line, bounded string representation of ``value`` for logging.

    Never raises. Replaces newlines, tabs, and Unicode line/paragraph
    separators with spaces, removes control, format and surrogate characters, collapses
    runs of spaces, strips ends, and truncates to at most ``max_chars``
    characters ending with ``...``.
    """
    try:
        raw = str(value)
    except Exception:
        return "<unprintable>"

    trans_map: dict[int, str | None] = {}
    for ch in set(raw):
        if ch in ("\n", "\r", "\t"):
            trans_map[ord(ch)] = " "
        else:
            cat = unicodedata.category(ch)
            if cat in ("Zl", "Zp"):
                trans_map[ord(ch)] = " "
            elif cat in ("Cc", "Cf", "Cs"):
                trans_map[ord(ch)] = None

    cleaned = raw.translate(trans_map) if trans_map else raw
    cleaned = _SPACES_RE.sub(" ", cleaned).strip()

    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars < 1:
        return ""
    if max_chars <= 3:
        return "..."[:max_chars]
    return cleaned[: max_chars - 3] + "..."
