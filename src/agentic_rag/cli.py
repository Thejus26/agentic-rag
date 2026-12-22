"""Command-line entry point for agentic_rag."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Sequence

from agentic_rag.agent import SYSTEM_PROMPT, Agent
from agentic_rag.config import Settings, load_settings
from agentic_rag.embeddings import EmbeddingClient, build_embedding_client
from agentic_rag.errors import (
    ConfigError,
    EmbeddingError,
    LLMError,
    LLMTimeoutError,
    MaxIterationsError,
    RateLimitError,
    RetrievalIndexError,
)
from agentic_rag.llm import LLMClient, build_llm_client, quiet_http_client_loggers
from agentic_rag.retrieval.citations import CitationLog
from agentic_rag.store import IndexMetadata, open_store
from agentic_rag.tools import build_default_registry
from agentic_rag.tools.search_documents import SearchBudget

EXIT_OK = 0
EXIT_LLM_ERROR = 1
EXIT_USAGE = 2
EXIT_CONFIG = 3
EXIT_MAX_STEPS = 4
EXIT_INDEX = 5
EXIT_EMBEDDING = 6
EXIT_INTERRUPTED = 130

_INGEST_HINT = r"Build or rebuild the index with: .\.venv\Scripts\python.exe scripts\ingest.py"
_QUIT_COMMANDS = frozenset({"exit", "quit"})
_QUIET_LIBRARIES = ("urllib3", "huggingface_hub", "fsspec", "filelock", "requests")


def _make_streams_safe() -> None:
    """Replace unencodable characters so Windows consoles never crash on output."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(errors="replace")
        except (OSError, ValueError):
            continue


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentic_rag",
        description="Answer questions over your indexed documents.",
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Single question to answer. Omit to start interactive mode.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase log verbosity (-v for INFO, -vv for DEBUG).",
    )
    return parser


def _configure_logging(verbosity: int) -> None:
    if verbosity >= 2:
        level = logging.DEBUG
    elif verbosity == 1:
        level = logging.INFO
    else:
        level = logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )
    quiet_http_client_loggers()
    # The root level above also opens up libraries the local embedder pulls in. At INFO or DEBUG
    # they log request URLs and absolute cache or lock-file paths, which the privacy rule forbids.
    for name in _QUIET_LIBRARIES:
        logging.getLogger(name).setLevel(logging.WARNING)


def _format_llm_error(exc: LLMError) -> str:
    if isinstance(exc, LLMTimeoutError):
        return "Error: the model API timed out"
    if isinstance(exc, RateLimitError):
        return "Error: the model API rate limit was reached"
    return f"Error: {exc}"


def _run_single(agent: Agent, question: str) -> int:
    try:
        answer = agent.run(question)
    except MaxIterationsError as exc:
        print(
            f"Error: the agent used all {exc.iterations} steps without finishing",
            file=sys.stderr,
        )
        return EXIT_MAX_STEPS
    except LLMError as exc:
        print(_format_llm_error(exc), file=sys.stderr)
        return EXIT_LLM_ERROR
    print(answer)
    return EXIT_OK


def _run_interactive(
    agent: Agent,
    passage_count: int,
    input_fn: Callable[[str], str],
) -> int:
    print(f"Loaded {passage_count} passages. Type 'exit' or 'quit' (or Ctrl+D) to quit.")
    while True:
        try:
            raw = input_fn("> ")
        except EOFError:
            return EXIT_OK
        question = raw.strip()
        if not question:
            continue
        if question.lower() in _QUIT_COMMANDS:
            return EXIT_OK
        try:
            answer = agent.run(question)
        except MaxIterationsError as exc:
            print(
                f"Error: the agent used all {exc.iterations} steps without finishing",
                file=sys.stderr,
            )
            agent.reset()
            continue
        except LLMError as exc:
            print(_format_llm_error(exc), file=sys.stderr)
            continue
        print(answer)


def main(
    argv: Sequence[str] | None = None,
    *,
    input_fn: Callable[[str], str] = input,
    settings_factory: Callable[[], Settings] = load_settings,
    embedder_factory: Callable[[Settings], EmbeddingClient] = build_embedding_client,
    llm_factory: Callable[[Settings], LLMClient] = build_llm_client,
) -> int:
    """Run the agentic_rag CLI and return a process exit code."""
    _make_streams_safe()
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else EXIT_USAGE

    _configure_logging(args.verbose)

    if args.question is not None and not args.question.strip():
        print("Error: the question must not be empty", file=sys.stderr)
        return EXIT_USAGE

    # One handler for startup and run: loading the embedder or reading the index can be slow, so
    # Ctrl+C there must end with the same message and exit code as Ctrl+C at the prompt.
    try:
        return _start(
            args.question,
            input_fn=input_fn,
            settings_factory=settings_factory,
            embedder_factory=embedder_factory,
            llm_factory=llm_factory,
        )
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return EXIT_INTERRUPTED


def _start(
    question: str | None,
    *,
    input_fn: Callable[[str], str],
    settings_factory: Callable[[], Settings],
    embedder_factory: Callable[[Settings], EmbeddingClient],
    llm_factory: Callable[[Settings], LLMClient],
) -> int:
    """Build the agent and run one question or the interactive loop."""
    try:
        settings = settings_factory()
    except ConfigError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_CONFIG

    try:
        embedder = embedder_factory(settings)
        expected = IndexMetadata(
            embedding_model=embedder.model_name,
            dimension=embedder.dimension,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
    except ConfigError as exc:
        # build_embedding_client raises this when it cannot find the project's pyproject.toml.
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except EmbeddingError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_EMBEDDING

    try:
        store = open_store(settings.index_dir, expected)
    except RetrievalIndexError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        print(_INGEST_HINT, file=sys.stderr)
        return EXIT_INDEX

    try:
        llm = llm_factory(settings)
    except ConfigError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    budget = SearchBudget(settings.max_searches)
    citations = CitationLog()
    registry = build_default_registry(
        settings,
        embedder,
        store,
        budget=budget,
        citations=citations,
    )
    agent = Agent(
        llm,
        registry,
        system_prompt=SYSTEM_PROMPT,
        max_iterations=settings.max_iterations,
        max_observation_chars=settings.max_observation_chars,
        citations=citations,
    )

    if question is not None:
        return _run_single(agent, question)
    return _run_interactive(agent, store.count(), input_fn)
