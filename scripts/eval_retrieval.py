"""Retrieval-only evaluation script over the configured index (no LLM calls)."""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from agentic_rag.config import Settings, load_settings
from agentic_rag.embeddings import EmbeddingClient, build_embedding_client
from agentic_rag.errors import ConfigError, EmbeddingError, RetrievalIndexError
from agentic_rag.evaluation import (
    DEFAULT_QUESTIONS_PATH,
    KINDS_WITH_SOURCE,
    Question,
    QuestionFileError,
    configure_logging,
    load_questions,
    make_streams_safe,
)
from agentic_rag.logtext import safe_log_text
from agentic_rag.retrieval.search import search
from agentic_rag.store import IndexMetadata, ReadableStore, open_store

NAME_CHARS = 200


@dataclass(frozen=True)
class RetrievalResult:
    """Outcome of running retrieval-only evaluation for one question."""

    question_id: str
    kind: str
    expected_source: str | None
    hit: bool | None
    rank: int | None
    top_score: float | None
    kept: int


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval quality against the question set without calling an LLM."
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=DEFAULT_QUESTIONS_PATH,
        help="Path to the question-set JSON file (default: docs/question-set.json).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of chunks to retrieve per query (default: settings.top_k).",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="Optional minimum similarity score threshold.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase log verbosity (-v for INFO, -vv for DEBUG).",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def evaluate_retrieval(
    questions: Sequence[Question],
    embedder: EmbeddingClient,
    store: ReadableStore,
    *,
    top_k: int,
    min_score: float | None = None,
) -> list[RetrievalResult]:
    """Run retrieval-only evaluation for ``questions`` without printing or writing anything."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if min_score is not None and math.isnan(min_score):
        raise ValueError("min_score must not be NaN")

    results: list[RetrievalResult] = []
    for q in questions:
        if q.kind == "no-search":
            results.append(
                RetrievalResult(
                    question_id=q.question_id,
                    kind=q.kind,
                    expected_source=None,
                    hit=None,
                    rank=None,
                    top_score=None,
                    kept=0,
                )
            )
            continue

        hits = search(q.question, embedder, store, top_k=top_k, min_score=min_score)
        top_score = hits[0].score if hits else None

        if q.kind == "unanswerable":
            results.append(
                RetrievalResult(
                    question_id=q.question_id,
                    kind=q.kind,
                    expected_source=None,
                    hit=None,
                    rank=None,
                    top_score=top_score,
                    kept=len(hits),
                )
            )
            continue

        rank: int | None = None
        for idx, hit in enumerate(hits, start=1):
            if hit.chunk.source == q.expected_source:
                rank = idx
                break
        results.append(
            RetrievalResult(
                question_id=q.question_id,
                kind=q.kind,
                expected_source=q.expected_source,
                hit=rank is not None,
                rank=rank,
                top_score=top_score,
                kept=len(hits),
            )
        )
    return results


def _fmt_score(score: float | None) -> str:
    # Three decimals: the answerable and unanswerable scores can be only 0.02 apart.
    return "-" if score is None else f"{score:.3f}"


def _print_results(results: Sequence[RetrievalResult]) -> None:
    for r in results:
        if r.kind == "no-search":
            print(f"{r.question_id} {r.kind} expected=none skipped")
        elif r.kind == "unanswerable":
            print(
                f"{r.question_id} {r.kind} expected=none n/a rank=- "
                f"top={_fmt_score(r.top_score)} kept={r.kept}"
            )
        else:
            status = "HIT" if r.hit else "MISS"
            rank_str = str(r.rank) if r.rank is not None else "-"
            expected = safe_log_text(r.expected_source or "none", NAME_CHARS)
            print(
                f"{r.question_id} {r.kind} expected={expected} {status} "
                f"rank={rank_str} top={_fmt_score(r.top_score)}"
            )

    print("Summary:")
    for kind in KINDS_WITH_SOURCE:
        subset = [r for r in results if r.kind == kind]
        if subset:
            hits = sum(1 for r in subset if r.hit)
            print(f"  {kind}: {hits}/{len(subset)}")

    answerable = [r for r in results if r.kind in KINDS_WITH_SOURCE]
    total_hits = sum(1 for r in answerable if r.hit)
    if answerable:
        rate = total_hits / len(answerable)
        print(f"  overall hit rate: {total_hits}/{len(answerable)} ({rate:.1%})")
    else:
        print("  overall hit rate: 0/0 (n/a)")

    ranks = [r.rank for r in answerable if r.hit and r.rank is not None]
    mean_rank = f"{sum(ranks) / len(ranks):.2f}" if ranks else "-"
    print(f"  mean rank of hits: {mean_rank}")

    hit_top_scores = [r.top_score for r in answerable if r.hit and r.top_score is not None]
    low_hit = _fmt_score(min(hit_top_scores) if hit_top_scores else None)
    print(f"  lowest top score (answerable hits): {low_hit}")

    unanswerable_scores = [
        r.top_score for r in results if r.kind == "unanswerable" and r.top_score is not None
    ]
    high_unans = _fmt_score(max(unanswerable_scores) if unanswerable_scores else None)
    print(f"  highest top score (unanswerable): {high_unans}")


def main(
    argv: Sequence[str] | None = None,
    *,
    settings_factory: Callable[[], Settings] = load_settings,
    embedder_factory: Callable[[Settings], EmbeddingClient] = build_embedding_client,
) -> int:
    """Run retrieval-only evaluation and return an exit code."""
    make_streams_safe()
    args = _parse_args(argv)
    configure_logging(args.verbose)

    # Checked first, so a bad option is reported before any file or model is loaded.
    if args.top_k is not None and args.top_k < 1:
        print("error: --top-k must be >= 1", file=sys.stderr)
        return 2
    if args.min_score is not None and math.isnan(args.min_score):
        print("error: --min-score must not be NaN", file=sys.stderr)
        return 2

    try:
        status, questions = load_questions(args.questions)
        if status == "draft":
            print("warning: question set status is 'draft'", file=sys.stderr)

        settings = settings_factory()
        top_k = settings.top_k if args.top_k is None else args.top_k
        min_score: float | None = args.min_score

        embedder = embedder_factory(settings)
        expected = IndexMetadata(
            embedding_model=embedder.model_name,
            dimension=embedder.dimension,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        store = open_store(settings.index_dir, expected)
        results = evaluate_retrieval(questions, embedder, store, top_k=top_k, min_score=min_score)
        _print_results(results)
        return 0
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 130
    except QuestionFileError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ConfigError as exc:
        print(f"error: {safe_log_text(exc, 200)}", file=sys.stderr)
        return 3
    except (EmbeddingError, RetrievalIndexError) as exc:
        print(f"error: {safe_log_text(str(exc), 200)}", file=sys.stderr)
        return 1
    except Exception as exc:
        # Reported, not swallowed: the class only, since the message can hold host paths.
        print(f"error: unexpected ({type(exc).__name__})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
