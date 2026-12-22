"""PDF byte builders, link helpers and the scripted end-to-end runner for offline tests."""

from __future__ import annotations

import copy
import os
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from agentic_rag.agent import SYSTEM_PROMPT, Agent, AnswerCheck
from agentic_rag.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    Settings,
    load_settings,
)
from agentic_rag.embeddings import EmbeddingClient
from agentic_rag.ingest.chunker import chunk_text
from agentic_rag.llm import LLMResponse, Message, ToolSchema
from agentic_rag.models import Chunk, SearchHit
from agentic_rag.retrieval.citations import CitationLog
from agentic_rag.store import IndexMetadata, ReadableStore
from agentic_rag.text import clean_text
from agentic_rag.tools import ToolRegistry, build_default_registry
from agentic_rag.tools.search_documents import SearchBudget
from tests.fakes import FakeEmbedder, FakeLLM, InMemoryVectorStore

if TYPE_CHECKING:
    from tests.conftest import Corpus


class _CountingStore:
    """Read-only wrapper that counts ``query()`` calls."""

    def __init__(self, inner: ReadableStore) -> None:
        self._inner = inner
        self.queries = 0

    @property
    def metadata(self) -> IndexMetadata:
        return self._inner.metadata

    def count(self) -> int:
        return self._inner.count()

    def query(self, embedding: list[float], top_k: int) -> list[SearchHit]:
        self.queries += 1
        return self._inner.query(embedding, top_k=top_k)


class _CountingEmbedder:
    """Wrapper that records the texts of every ``embed()`` call made through it."""

    def __init__(self, inner: EmbeddingClient) -> None:
        self._inner = inner
        self.model_name = inner.model_name
        self.calls: list[tuple[str, ...]] = []

    @property
    def dimension(self) -> int:
        return self._inner.dimension

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(tuple(texts))
        return self._inner.embed(texts)


@dataclass(frozen=True)
class RunResult:
    """Captured outcome of a single scripted end-to-end agent run."""

    answer: str | None
    history: tuple[Message, ...]
    calls: list[tuple[tuple[Message, ...], tuple[ToolSchema, ...], str]]
    error: Exception | None
    citations: CitationLog
    check: AnswerCheck | None
    store_queries: int
    embed_calls: list[tuple[str, ...]]
    budget: SearchBudget
    registry: ToolRegistry
    fake: FakeLLM
    settings: Settings
    unused_replies: int
    # Registry contents taken before the run, to prove the tool set never changes.
    schemas_before: tuple[ToolSchema, ...]
    names_before: tuple[str, ...]


def stub_metadata() -> IndexMetadata:
    """Index metadata for the stub stores, matching the config.py chunking defaults."""
    return IndexMetadata(
        embedding_model="fake-embedder",
        dimension=64,
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
    )


class EmptyStore:
    """Read-only store stub (metadata, count, query only) that always returns no hits."""

    @property
    def metadata(self) -> IndexMetadata:
        return stub_metadata()

    def count(self) -> int:
        return 1

    def query(self, embedding: list[float], top_k: int) -> list[SearchHit]:
        del embedding, top_k
        return []


class SingleHitStore:
    """Read-only store stub (metadata, count, query only) that returns one configured hit."""

    def __init__(self, hit: SearchHit) -> None:
        self._hit = hit

    @property
    def metadata(self) -> IndexMetadata:
        return stub_metadata()

    def count(self) -> int:
        return 1

    def query(self, embedding: list[float], top_k: int) -> list[SearchHit]:
        del embedding, top_k
        return [self._hit]


def run_scripted(
    corpus: Corpus,
    script: list[LLMResponse | Exception],
    question: str,
    *,
    settings_overrides: dict[str, str] | None = None,
    store: ReadableStore | None = None,
    embedder: EmbeddingClient | None = None,
) -> RunResult:
    """Run the real ``Agent`` and default registry offline with scripted LLM replies."""
    settings = make_settings(corpus.root, corpus.tmp_path / "index", **(settings_overrides or {}))
    base_embedder: EmbeddingClient = embedder if embedder is not None else FakeEmbedder()
    # Chunking comes from the settings (config.py defaults plus overrides), so the index
    # metadata agrees with ``Settings``. The index is built with the unwrapped embedder, so the
    # counting wrapper below records only what the agent run itself embeds.
    raw_store: ReadableStore = (
        store
        if store is not None
        else build_index(corpus.root, base_embedder, settings.chunk_size, settings.chunk_overlap)
    )
    active_embedder = _CountingEmbedder(base_embedder)
    counting_store = _CountingStore(raw_store)
    budget = SearchBudget(settings.max_searches)
    citations = CitationLog()
    registry = build_default_registry(
        settings,
        active_embedder,
        counting_store,
        budget=budget,
        citations=citations,
    )
    # A deep copy: ToolSchema is frozen but its ``parameters`` dict is not, and the live objects
    # are the ones FakeLLM records, so an alias would hide an in-place edit during the run.
    schemas_before = copy.deepcopy(registry.schemas())
    names_before = registry.names()
    fake = FakeLLM(script)
    agent = Agent(
        fake,
        registry,
        system_prompt=SYSTEM_PROMPT,
        max_iterations=settings.max_iterations,
        max_observation_chars=settings.max_observation_chars,
        citations=citations,
    )

    answer: str | None = None
    error: Exception | None = None
    try:
        answer = agent.run(question)
    except AssertionError:
        # FakeLLM raises AssertionError when the script is too short: fail the test loudly.
        raise
    except Exception as exc:  # noqa: BLE001 - captured for test assertions
        error = exc

    embed_calls = list(active_embedder.calls)
    unused_replies = fake.remaining

    return RunResult(
        answer=answer,
        history=agent.history,
        calls=fake.calls,
        error=error,
        citations=citations,
        check=agent.last_answer_check,
        store_queries=counting_store.queries,
        embed_calls=embed_calls,
        budget=budget,
        registry=registry,
        fake=fake,
        settings=settings,
        unused_replies=unused_replies,
        schemas_before=schemas_before,
        names_before=names_before,
    )


def make_settings(corpus_root: Path, index_dir: Path, **overrides: str) -> Settings:
    """Build validated ``Settings`` with placeholder values for offline tests."""
    env: dict[str, str] = {
        "LLM_API_KEY": "test-key",
        "MODEL_NAME": "test-model",
        "EMBEDDING_MODEL": "test-embed-model",
        "CORPUS_DIR": str(corpus_root),
        "INDEX_DIR": str(index_dir),
    }
    env.update(overrides)
    return load_settings(env=env)


def build_index(
    corpus_root: Path,
    embedder: EmbeddingClient,
    chunk_size: int = 200,
    overlap: int = 20,
) -> InMemoryVectorStore:
    """Build an in-memory index from ``.txt`` and ``.md`` files under ``corpus_root``."""
    meta = IndexMetadata(
        embedding_model=embedder.model_name,
        dimension=embedder.dimension,
        chunk_size=chunk_size,
        chunk_overlap=overlap,
    )
    store = InMemoryVectorStore(meta)
    chunks: list[Chunk] = []
    for path in sorted(corpus_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".txt", ".md"}:
            continue
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        source = path.relative_to(corpus_root).as_posix()
        for raw_chunk in chunk_text(
            raw_text, source=source, page=None, chunk_size=chunk_size, overlap=overlap
        ):
            cleaned = clean_text(raw_chunk.text, chunk_size)
            if not cleaned:
                continue
            chunks.append(
                Chunk(
                    id=raw_chunk.id,
                    source=raw_chunk.source,
                    page=raw_chunk.page,
                    index=raw_chunk.index,
                    text=cleaned,
                )
            )
    if chunks:
        vectors = embedder.embed([c.text for c in chunks])
        store.add(chunks, vectors)
    return store


def dump_index(store: ReadableStore) -> list[tuple[str, str, int | None, int, str]]:
    """Return every chunk as ``(id, source, page, index, text)``, sorted, for exact comparison."""
    count = store.count()
    if count == 0:
        return []
    probe = [1.0] + [0.0] * (store.metadata.dimension - 1)
    hits = store.query(probe, top_k=count)
    return sorted(
        (h.chunk.id, h.chunk.source, h.chunk.page, h.chunk.index, h.chunk.text) for h in hits
    )


def make_dir_link(link: Path, target: Path) -> None:
    """Create a directory junction (Windows) or symlink; skip the test if the OS refuses."""
    if os.name == "nt":
        res = subprocess.run(  # noqa: S603
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],  # noqa: S607
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            pytest.skip(f"OS does not allow creating junction: {res.stderr.strip()}")
    else:
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"OS does not allow creating symlink: {exc}")


def make_file_link(link: Path, target: Path) -> None:
    """Create a file symlink; skip the test if the OS or user rights refuse."""
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"OS does not allow creating a file symlink: {exc}")


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_pdf_bytes(pages: list[str]) -> bytes:
    """Build a minimal valid PDF with one page per entry in *pages*."""
    objects: list[bytes] = []

    # 1: Catalog
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    # 2: Pages (kids filled in below)
    page_obj_ids = [4 + 2 * i for i in range(len(pages))]
    kids = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode("ascii"))
    # 3: Font
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for i, text in enumerate(pages):
        content_id = 5 + 2 * i
        # Page object
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        # Content stream
        if text:
            stream = f"BT /F1 12 Tf 72 720 Td ({_pdf_escape(text)}) Tj ET".encode("latin-1")
        else:
            stream = b""
        objects.append(
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream"
        )

    parts: list[bytes] = [b"%PDF-1.4\n"]
    offsets: list[int] = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(sum(len(p) for p in parts))
        parts.append(f"{idx} 0 obj\n".encode("ascii") + obj + b"\nendobj\n")

    xref_offset = sum(len(p) for p in parts)
    parts.append(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    parts.append(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        parts.append(f"{off:010d} 00000 n \n".encode("ascii"))

    parts.append(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return b"".join(parts)


def build_scanned_pdf_bytes(num_pages: int = 1) -> bytes:
    """Build a valid PDF whose pages contain no extractable text."""
    return build_pdf_bytes(["" for _ in range(num_pages)])
