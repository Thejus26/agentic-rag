"""Hand-written PDF byte builders and link helpers for offline tests."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from agentic_rag.config import Settings, load_settings
from agentic_rag.embeddings import EmbeddingClient
from agentic_rag.ingest.chunker import chunk_text
from agentic_rag.models import Chunk
from agentic_rag.store import IndexMetadata, ReadableStore
from agentic_rag.text import clean_text
from tests.fakes import InMemoryVectorStore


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
