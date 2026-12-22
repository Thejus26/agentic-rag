"""Question-set loading and script setup shared by the evaluation scripts."""

from __future__ import annotations

import json
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from agentic_rag.logtext import safe_log_text

PROJECT_LOGGER = "agentic_rag"
QUIET_LIBRARIES = ("pypdf",)
FOREIGN_LOG_CHARS = 300
UNPRINTABLE_LOG_MESSAGE = "<unprintable log message>"

DEFAULT_QUESTIONS_PATH = Path("docs") / "question-set.json"
VALID_KINDS = frozenset({"no-search", "single-search", "needs-rewrite", "unanswerable"})
KINDS_WITH_SOURCE = ("single-search", "needs-rewrite")
# Ids are printed on result lines, so no spaces or control characters can forge one.
QUESTION_ID_PATTERN = re.compile(r"[A-Za-z0-9_.-]{1,64}")


@dataclass(frozen=True)
class Question:
    """Single evaluation question loaded from the question-set JSON."""

    question_id: str
    question: str
    kind: str
    expected_source: str | None
    expected_phrases: tuple[str, ...] = ()


class QuestionFileError(ValueError):
    """Raised when the question-set JSON cannot be read or fails validation."""


class _SanitizeForeignRecords(logging.Filter):
    """Make records from other libraries single-line and traceback-free."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.name != PROJECT_LOGGER and not record.name.startswith(f"{PROJECT_LOGGER}."):
            try:
                message = safe_log_text(record.getMessage(), FOREIGN_LOG_CHARS)
            except Exception:
                message = UNPRINTABLE_LOG_MESSAGE
            record.msg = message
            record.args = None
            record.exc_info = None
            record.exc_text = None
            record.stack_info = None
        return True


def make_streams_safe() -> None:
    """Never let an unencodable character fail a run that already succeeded."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(errors="backslashreplace")
        except (OSError, ValueError):
            continue


def configure_logging(verbosity: int) -> None:
    if verbosity >= 2:
        level = logging.DEBUG
    elif verbosity == 1:
        level = logging.INFO
    else:
        # The store logs a WARNING before refusing an index; the one-line error already says it.
        level = logging.ERROR
    logging.basicConfig(
        level=logging.WARNING,
        stream=sys.stderr,
        format="%(levelname)s %(name)s: %(message)s",
        force=True,
    )
    for handler in logging.getLogger().handlers:
        handler.addFilter(_SanitizeForeignRecords())
    logging.getLogger(PROJECT_LOGGER).setLevel(level)
    for name in QUIET_LIBRARIES:
        logging.getLogger(name).setLevel(logging.ERROR)


def is_corpus_relative(source: str) -> bool:
    """Return True for a printable relative path that cannot leave the corpus."""
    windows = PureWindowsPath(source)
    return (
        source.isprintable()
        and not windows.anchor
        and not PurePosixPath(source).is_absolute()
        and ".." not in windows.parts
    )


def load_questions(path: Path) -> tuple[str, list[Question]]:
    """Read and validate the question-set JSON, returning ``(status, questions)``."""
    try:
        # utf-8-sig: Windows PowerShell 5.1 writes a byte order mark with -Encoding utf8.
        raw = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise QuestionFileError("question file could not be read") from exc
    try:
        data: Any = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise QuestionFileError("question file is not valid JSON") from exc

    if not isinstance(data, dict):
        raise QuestionFileError("question file must contain a JSON object")

    status = data.get("status")
    if not isinstance(status, str) or status not in {"draft", "reviewed"}:
        raise QuestionFileError("question file status must be 'draft' or 'reviewed'")

    raw_questions = data.get("questions")
    if not isinstance(raw_questions, list) or not raw_questions:
        raise QuestionFileError("question file must contain a non-empty 'questions' list")

    questions: list[Question] = []
    seen_ids: set[str] = set()
    for item in raw_questions:
        if not isinstance(item, dict):
            raise QuestionFileError("each question entry must be a JSON object")
        qid = item.get("id")
        text = item.get("question")
        kind = item.get("kind")
        expected = item.get("expected_source")
        if not isinstance(qid, str) or not QUESTION_ID_PATTERN.fullmatch(qid):
            raise QuestionFileError("each question needs an 'id' of letters, digits, '_', '.', '-'")
        if qid in seen_ids:
            raise QuestionFileError(f"duplicate question id: {qid}")
        seen_ids.add(qid)
        if not isinstance(text, str) or not text.strip():
            raise QuestionFileError(f"{qid}: 'question' must be a non-empty string")
        if not isinstance(kind, str) or kind not in VALID_KINDS:
            raise QuestionFileError(f"{qid}: invalid kind")
        if kind in KINDS_WITH_SOURCE:
            if not isinstance(expected, str) or not expected.strip():
                raise QuestionFileError(f"{qid}: expected_source is required for kind {kind}")
            if not is_corpus_relative(expected):
                raise QuestionFileError(f"{qid}: expected_source must be a corpus-relative name")
        elif expected is not None:
            raise QuestionFileError(f"{qid}: expected_source must be null for kind {kind}")
        phrases = item.get("expected_phrases", [])
        if not isinstance(phrases, list) or not all(
            isinstance(p, str) and p.strip() for p in phrases
        ):
            raise QuestionFileError(f"{qid}: expected_phrases must be non-empty strings")
        questions.append(
            Question(
                question_id=qid,
                question=text,
                kind=kind,
                expected_source=expected,
                expected_phrases=tuple(phrases),
            )
        )
    return status, questions
