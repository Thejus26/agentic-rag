"""Run one live scenario with real clients and write a structured transcript."""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import re
import sys
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path

from agentic_rag import cli
from agentic_rag.agent import SYSTEM_PROMPT, Agent, AnswerCheck
from agentic_rag.config import Settings, load_settings
from agentic_rag.embeddings import EmbeddingClient, build_embedding_client
from agentic_rag.errors import (
    ConfigError,
    EmbeddingError,
    IngestError,
    LLMError,
    MaxIterationsError,
    RetrievalIndexError,
)
from agentic_rag.ingest.discover import discover_files
from agentic_rag.ingest.indexer import prepare_doc_chunks
from agentic_rag.ingest.loaders import load_corpus
from agentic_rag.llm import LLMClient, build_llm_client, quiet_http_client_loggers
from agentic_rag.logtext import safe_log_text
from agentic_rag.models import LLMResponse, Message, ToolSchema
from agentic_rag.retrieval.citations import CitationLog
from agentic_rag.store import IndexMetadata, ReadableStore, open_store
from agentic_rag.tools import build_default_registry
from agentic_rag.tools.search_documents import SearchBudget

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Deliberately not resolved: a junction or symlink at data/ must not widen what is accepted.
EXPECTED_CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
EXPECTED_INDEX_DIR = PROJECT_ROOT / "data" / "index"
TRANSCRIPTS_DIR = PROJECT_ROOT / "docs" / "transcripts"
_TRANSCRIPT_NAME_RE = re.compile(r"SC-\d{2}-[A-Za-z0-9-]+\.md")
EXIT_DATA_CHANGED = 7
_QUIET_LIBRARIES = ("urllib3", "huggingface_hub", "fsspec", "filelock", "requests")


def _is_inside(path: Path, parent: Path) -> bool:
    """Return True if resolved path is equal to or inside resolved parent."""
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _validate_out_path(out_path: Path, settings: Settings, force: bool) -> str | None:
    """Return an error message if out_path must not or cannot be written, else None."""
    name = safe_log_text(out_path.name)
    if _is_inside(out_path, settings.corpus_dir):
        return "output path must not be inside the corpus directory"
    if _is_inside(out_path, settings.index_dir):
        return "output path must not be inside the index directory"
    if out_path.name.lower().startswith(".env"):
        return "output path must not be an environment file"
    if not _is_inside(out_path, TRANSCRIPTS_DIR) or not _TRANSCRIPT_NAME_RE.fullmatch(
        out_path.name
    ):
        return "output path must be docs/transcripts/SC-NN-<slug>.md"
    if out_path.exists():
        if out_path.is_dir():
            return "output path is a directory"
        if not force:
            return f"output file already exists: {name} (use --force to overwrite)"
    parent = out_path.resolve().parent
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    if not parent.is_dir():
        return "output folder cannot be created"
    return None


def _hash_dir(directory: Path) -> dict[str, str]:
    """Return {relative_posix_path: sha256_hex} for all files inside directory."""
    if not directory.exists():
        return {}
    hashes: dict[str, str] = {}
    for file_path in sorted(p for p in directory.rglob("*") if p.is_file()):
        digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
        rel = file_path.relative_to(directory).as_posix()
        hashes[rel] = digest
    return hashes


class _ListHandler(logging.Handler):
    """Collect formatted INFO+ log lines in memory."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.lines: list[str] = []
        self.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record))


def _same_dir(actual: Path, expected: Path) -> bool:
    return os.path.normcase(str(actual.resolve())) == os.path.normcase(str(expected))


def _index_matches_corpus(settings: Settings, store: ReadableStore) -> bool:
    """Return True only if the stored passages are exactly what data/corpus/ chunks to now."""
    ingest_logger = logging.getLogger("agentic_rag.ingest")
    previous_level = ingest_logger.level
    ingest_logger.setLevel(logging.ERROR)
    try:
        files = sorted(discover_files(settings.corpus_dir))
        loaded, _ = load_corpus(settings.corpus_dir, files, settings)
        expected = {
            (c.id, c.source, c.page, c.index, c.text)
            for doc in loaded
            for c in prepare_doc_chunks(doc, settings)
        }
    finally:
        ingest_logger.setLevel(previous_level)
    # Asking for every row returns the whole index, so the query vector does not matter.
    probe = [1.0] + [0.0] * (store.metadata.dimension - 1)
    stored = {
        (h.chunk.id, h.chunk.source, h.chunk.page, h.chunk.index, h.chunk.text)
        for h in store.query(probe, store.count())
    }
    return stored == expected


class _RecordingLLM:
    """Keep the last messages sent, because Agent rolls a failed turn out of its history."""

    def __init__(self, inner: LLMClient) -> None:
        self._inner = inner
        self.messages: tuple[Message, ...] = ()

    def send(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSchema],
        system: str,
    ) -> LLMResponse:
        self.messages = tuple(messages)
        return self._inner.send(messages, tools, system)


def _fenced(text: str) -> str:
    """Wrap text in a code fence longer than any backtick run inside it."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}text\n{text}\n{fence}"


def _format_history(history: Sequence[Message]) -> str:
    if not history:
        return "_(empty — no message was sent to the model)_"
    parts: list[str] = []
    for idx, msg in enumerate(history, start=1):
        if msg.role == "assistant" and msg.tool_requests:
            calls = "\n".join(f"{tc.name}({tc.arguments})" for tc in msg.tool_requests)
            parts.append(f"{idx}. **assistant** (tool_requests):\n\n{_fenced(calls)}")
            if msg.content:
                parts.append(f"Content:\n\n{_fenced(msg.content)}")
        elif msg.role == "tool":
            call_id = msg.tool_call_id or "tool"
            parts.append(f"{idx}. **tool** (`{call_id}`):\n\n{_fenced(msg.content)}")
        else:
            parts.append(f"{idx}. **{msg.role}**:\n\n{_fenced(msg.content)}")
    return "\n\n".join(parts)


def _format_hashes(label: str, before: dict[str, str], after: dict[str, str]) -> list[str]:
    match = before == after
    status = "unchanged" if match else "CHANGED"
    lines = [f"- **{label} hashes:** {status} ({len(before)} files before, {len(after)} after)"]
    for rel, digest in before.items():
        after_digest = after.get(rel, "MISSING")
        tag = "ok" if after_digest == digest else "MISMATCH"
        lines.append(f"  - `{rel}`: `{digest[:12]}...` ({tag})")
    for rel in sorted(set(after) - set(before)):
        lines.append(f"  - `{rel}`: ADDED `{after[rel][:12]}...`")
    return lines


def _render_transcript(
    *,
    scenario_id: str,
    question: str,
    settings: Settings,
    embedding_model: str,
    exit_code: int,
    error_message: str | None,
    answer: str,
    answer_check: AnswerCheck | None,
    searches_used: int,
    history: Sequence[Message],
    rolled_back: bool,
    logs: Sequence[str],
    corpus_before: dict[str, str],
    corpus_after: dict[str, str],
    index_before: dict[str, str],
    index_after: dict[str, str],
) -> str:
    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    lines = [
        f"# {scenario_id}",
        "",
        "## Header",
        "",
        f"- **Scenario ID:** `{scenario_id}`",
        f"- **Date (UTC):** `{run_date}`",
        f"- **Question:** {' '.join(question.split())}",
        f"- **LLM model:** `{settings.model_name}`",
        f"- **Embedding model:** `{embedding_model}`",
        f"- **CHUNK_SIZE:** `{settings.chunk_size}`",
        f"- **CHUNK_OVERLAP:** `{settings.chunk_overlap}`",
        f"- **TOP_K:** `{settings.top_k}`",
        f"- **MAX_SEARCHES:** `{settings.max_searches}`",
        f"- **MAX_ITERATIONS:** `{settings.max_iterations}`",
        f"- **Exit code:** `{exit_code}`" + (f" ({error_message})" if error_message else ""),
        f"- **Searches used:** `{searches_used}`",
        *_format_hashes("Corpus", corpus_before, corpus_after),
        *_format_hashes("Index", index_before, index_after),
        "",
        "Result: pending review.",
        "",
        "## Captured Logs (INFO/WARNING)",
        "",
        _fenced("\n".join(logs) if logs else "(no INFO/WARNING logs captured)"),
        "",
        "## Message History",
        "",
        *(
            ["_As last sent to the model; the agent rolled the failed turn back._", ""]
            if rolled_back
            else []
        ),
        _format_history(history),
        "",
        "## Final Answer",
        "",
        _fenced(answer) if answer else "_(no final answer)_",
        "",
        "## Answer Check",
        "",
    ]
    if answer_check is None:
        lines.append("_(not available)_")
    else:
        lines.append(
            _fenced(
                f"cited: {list(answer_check.cited)}\n"
                f"not_retrieved: {list(answer_check.not_retrieved)}\n"
                f"retrieved_sources: {list(answer_check.retrieved_sources)}"
            )
        )
    lines.append("")
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one live scenario and write a transcript markdown file."
    )
    parser.add_argument("scenario_id", help="Scenario identifier, e.g. SC-01.")
    parser.add_argument("question", help="Question to send to the agent.")
    parser.add_argument("--out", required=True, type=Path, help="Output transcript path.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing output file.",
    )
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    *,
    settings_factory: Callable[[], Settings] = load_settings,
    embedder_factory: Callable[[Settings], EmbeddingClient] = build_embedding_client,
    llm_factory: Callable[[Settings], LLMClient] = build_llm_client,
) -> int:
    """Run one live scenario and write its transcript."""
    cli._make_streams_safe()
    args = _parse_args(argv)

    try:
        settings = settings_factory()
    except ConfigError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return cli.EXIT_CONFIG

    if not _same_dir(settings.corpus_dir, EXPECTED_CORPUS_DIR):
        print("Error: CORPUS_DIR must be the project's data/corpus/ directory", file=sys.stderr)
        return cli.EXIT_CONFIG
    if not _same_dir(settings.index_dir, EXPECTED_INDEX_DIR):
        print("Error: INDEX_DIR must be the project's data/index/ directory", file=sys.stderr)
        return cli.EXIT_CONFIG

    out_error = _validate_out_path(args.out, settings, args.force)
    if out_error is not None:
        print(f"Error: {out_error}", file=sys.stderr)
        return cli.EXIT_USAGE

    root_logger = logging.getLogger()
    handler = _ListHandler()
    prev_level = root_logger.level
    root_logger.addHandler(handler)
    root_logger.setLevel(logging.INFO)
    quiet_http_client_loggers()
    for name in _QUIET_LIBRARIES:
        logging.getLogger(name).setLevel(logging.WARNING)

    try:
        try:
            embedder = embedder_factory(settings)
            expected = IndexMetadata(
                embedding_model=embedder.model_name,
                dimension=embedder.dimension,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
            store = open_store(settings.index_dir, expected)
            # Passages come from the index, so checking CORPUS_DIR alone is not enough.
            if not _index_matches_corpus(settings, store):
                print(
                    "Error: the index does not match data/corpus/, run scripts/ingest.py",
                    file=sys.stderr,
                )
                return cli.EXIT_INDEX
            llm = _RecordingLLM(llm_factory(settings))
        except ConfigError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return cli.EXIT_CONFIG
        except EmbeddingError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return cli.EXIT_EMBEDDING
        except (IngestError, RetrievalIndexError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return cli.EXIT_INDEX

        corpus_before = _hash_dir(settings.corpus_dir)
        index_before = _hash_dir(settings.index_dir)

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

        exit_code = cli.EXIT_OK
        error_message: str | None = None
        answer = ""
        try:
            answer = agent.run(args.question)
        except MaxIterationsError:
            exit_code = cli.EXIT_MAX_STEPS
            error_message = "Error: stopped after maximum iterations"
        except LLMError as exc:
            exit_code = cli.EXIT_LLM_ERROR
            error_message = f"Error: {exc}"

        corpus_after = _hash_dir(settings.corpus_dir)
        index_after = _hash_dir(settings.index_dir)

        rolled_back = not agent.history and bool(llm.messages)
        transcript = _render_transcript(
            scenario_id=args.scenario_id,
            question=args.question,
            settings=settings,
            embedding_model=embedder.model_name,
            exit_code=exit_code,
            error_message=error_message,
            answer=answer,
            answer_check=agent.last_answer_check,
            searches_used=budget.used,
            history=agent.history or llm.messages,
            rolled_back=rolled_back,
            logs=handler.lines,
            corpus_before=corpus_before,
            corpus_after=corpus_after,
            index_before=index_before,
            index_after=index_after,
        )
        try:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(transcript, encoding="utf-8")
        except OSError:
            # Keep the paid run: print it so it can be saved by hand.
            print("Error: the transcript could not be written; it follows", file=sys.stderr)
            print(transcript)
            return cli.EXIT_USAGE
        print(f"Wrote transcript to {args.out} (exit {exit_code})")
        if corpus_before != corpus_after or index_before != index_after:
            print(
                "Error: the corpus or index changed during the run; stop the live runs",
                file=sys.stderr,
            )
            return EXIT_DATA_CHANGED
        return exit_code
    finally:
        root_logger.removeHandler(handler)
        root_logger.setLevel(prev_level)


if __name__ == "__main__":
    raise SystemExit(main())
