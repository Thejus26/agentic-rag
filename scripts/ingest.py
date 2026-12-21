"""CLI script to ingest the configured corpus into the vector index."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from agentic_rag.config import load_settings
from agentic_rag.embeddings import build_embedding_client
from agentic_rag.errors import ConfigError, EmbeddingError, IngestError, RetrievalIndexError
from agentic_rag.ingest import IngestReport, ingest_corpus
from agentic_rag.logtext import safe_log_text

PROJECT_LOGGER = "agentic_rag"
QUIET_LIBRARIES = ("pypdf",)
FOREIGN_LOG_CHARS = 300
NAME_CHARS = 200  # longer than the 80-char log default so nested names stay distinguishable
UNPRINTABLE_LOG_MESSAGE = "<unprintable log message>"


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build or rebuild the corpus vector index.")
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase log verbosity (-v for INFO, -vv for DEBUG).",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


class _SanitizeForeignRecords(logging.Filter):
    """Make records from other libraries single-line and traceback-free.

    Our own loggers already pass names through safe_log_text. A library such as pypdf can put
    text taken from a document into its warnings, and a traceback can hold host paths.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if record.name != PROJECT_LOGGER and not record.name.startswith(f"{PROJECT_LOGGER}."):
            # Filters run outside the handler's own error handling, so an exception here would
            # reach the library that logged. A malformed call (wrong number of %s arguments, a
            # message whose __str__ raises) must cost one placeholder line, never the ingest.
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


def _make_streams_safe() -> None:
    """Never let an unencodable character (a file name) fail a run that already succeeded.

    With output redirected on Windows the stream uses the locale code page, and print() or a
    log handler would raise UnicodeEncodeError for, say, a Cyrillic file name.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(errors="backslashreplace")
        except (OSError, ValueError):
            # A closed or detached stream cannot be reconfigured (it flushes first). Use it as is:
            # this must not turn into a traceback before the run has even started.
            continue


def _configure_logging(verbosity: int) -> None:
    if verbosity >= 2:
        level = logging.DEBUG
    elif verbosity == 1:
        level = logging.INFO
    else:
        level = logging.WARNING
    # Root stays at WARNING: -v must not switch on httpx, huggingface_hub or urllib3 logging,
    # which can include request URLs. Records from our own loggers still reach the root handler.
    logging.basicConfig(
        level=logging.WARNING,
        stream=sys.stderr,
        format="%(levelname)s %(name)s: %(message)s",
        force=True,
    )
    for handler in logging.getLogger().handlers:
        handler.addFilter(_SanitizeForeignRecords())
    logging.getLogger(PROJECT_LOGGER).setLevel(level)
    # pypdf warns by default and its messages for a broken PDF can quote bytes from the document.
    # The loader already logs its own "Skipping <name>: <reason>" line, so only errors get through.
    for name in QUIET_LIBRARIES:
        logging.getLogger(name).setLevel(logging.ERROR)


def _print_report(report: IngestReport) -> None:
    print(
        f"Indexed {len(report.files_indexed)} files "
        f"({report.chunk_count} chunks) using {safe_log_text(report.embedding_model)}."
    )
    for source in report.files_indexed:
        print(f"  indexed: {safe_log_text(source, NAME_CHARS)}")
    if report.files_skipped:
        print(f"Skipped {len(report.files_skipped)} files:")
        for skipped in report.files_skipped:
            name = safe_log_text(skipped.source, NAME_CHARS)
            print(f"  skipped: {name} ({safe_log_text(skipped.reason)})")


def main(argv: Sequence[str] | None = None) -> int:
    """Run corpus ingestion and print a concise summary."""
    args = _parse_args(argv)
    _make_streams_safe()
    _configure_logging(args.verbose)

    try:
        settings = load_settings()
        embedder = build_embedding_client(settings)
        report = ingest_corpus(settings, embedder)
        _print_report(report)
    except ConfigError as exc:
        print(f"Configuration error: {safe_log_text(exc)}", file=sys.stderr)
        return 3
    except (IngestError, EmbeddingError, RetrievalIndexError) as exc:
        print(f"Ingest error: {safe_log_text(exc)}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        # Reported, not swallowed: print the class only, since the message can hold host paths
        # or document text, and a traceback would show both.
        print(f"Unexpected error ({type(exc).__name__})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
