"""Embedding client: a small protocol and a local ``fastembed`` implementation.

Ingestion (spec 10) and search (spec 12) depend only on :class:`EmbeddingClient`, so tests can use
``FakeEmbedder`` and the model can be swapped. Spec 05 chose a local model, so there is no HTTP
code, API key, retry or response cap here: the model runs in-process and never sees the network
after it is loaded.

Failures become :class:`EmbeddingError` with fixed wording. The messages never contain document
text, host paths or the raw text of the underlying exception (the cause is chained instead).

The chained ``__cause__`` is NOT sanitized: it can hold the cache path, a download URL or batch
text. Callers must not log tracebacks (``logger.exception``, ``exc_info=True``) to a sink that is
model-visible or shared. Log records written by this module carry only fixed text, the model
name, batch sizes, timings and exception class names.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol

from agentic_rag.config import EMBEDDING_BATCH_SIZE, Settings, default_model_cache_dir
from agentic_rag.errors import EmbeddingError

logger = logging.getLogger(__name__)

MSG_LOAD_FAILED = "could not load the embedding model"
MSG_MODEL_FAILED = "the embedding model failed"
MSG_MALFORMED = "malformed reply from the embedding model"
MSG_SIZE_CHANGED = "embedding size changed"

# Short fixed text used when `dimension` is read before any real call.
_PROBE_TEXT = "dimension probe"


class EmbeddingClient(Protocol):
    """Turns texts into vectors: one vector per text, in order, all of size ``dimension``."""

    model_name: str

    @property
    def dimension(self) -> int:
        """Vector size of the model."""
        ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed texts. Raises ``ValueError`` for blank text, ``EmbeddingError`` on failure."""
        ...


class _TextModel(Protocol):
    """The part of ``fastembed.TextEmbedding`` this module uses."""

    def embed(self, documents: Iterable[str], batch_size: int = ...) -> Iterable[Any]:
        """Yield one vector (array-like of numbers) per document."""
        ...


ModelFactory = Callable[[str, str], _TextModel]


def _load_fastembed(model_name: str, cache_dir: str) -> _TextModel:
    """Load the real model. Imported lazily so importing this module stays cheap and offline."""
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=model_name, cache_dir=cache_dir)


class FastEmbedClient:
    """Local embedder. The model is loaded on first use, then reused."""

    def __init__(
        self,
        model_name: str,
        cache_dir: Path,
        *,
        model_factory: ModelFactory = _load_fastembed,
    ) -> None:
        self.model_name = model_name
        self._cache_dir = cache_dir
        self._model_factory = model_factory
        self._model: _TextModel | None = None
        self._dimension: int | None = None

    @property
    def dimension(self) -> int:
        """Vector size. Learned from the first reply; reading it early makes one probe call."""
        if self._dimension is None:
            self.embed([_PROBE_TEXT])
        dimension = self._dimension
        if dimension is None:  # pragma: no cover - embed() sets it whenever it returns
            raise EmbeddingError(MSG_MALFORMED)
        return dimension

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed texts in batches; return one vector per text, in input order."""
        # A str is a Sequence[str], so mypy allows it: reject it, or it embeds one letter each.
        if isinstance(texts, str):
            raise TypeError("texts must be a sequence of strings, not a single string")
        # Checked first so no provider can disagree about blank input, and before any model load.
        if any(not text.strip() for text in texts):
            raise ValueError("texts must not be empty or whitespace-only")
        if not texts:
            return []

        model = self._get_model()
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            batch = list(texts[start : start + EMBEDDING_BATCH_SIZE])
            vectors.extend(self._embed_batch(model, batch))
        return vectors

    def _get_model(self) -> _TextModel:
        if self._model is None:
            logger.info("loading embedding model %s", self.model_name)
            try:
                self._cache_dir.mkdir(parents=True, exist_ok=True)
                self._model = self._model_factory(self.model_name, str(self._cache_dir))
            except Exception as exc:
                # Cause is chained, not formatted into the message: it can hold host paths.
                logger.warning("embedding model load failed (%s)", type(exc).__name__)
                raise EmbeddingError(MSG_LOAD_FAILED) from exc
        return self._model

    def _embed_batch(self, model: _TextModel, batch: list[str]) -> list[list[float]]:
        started = time.monotonic()
        try:
            # fastembed returns a generator, so errors can surface while iterating: keep the
            # iteration inside the try.
            rows = list(model.embed(batch, batch_size=len(batch)))
        except Exception as exc:
            logger.warning("embedding model call failed (%s)", type(exc).__name__)
            raise EmbeddingError(MSG_MODEL_FAILED) from exc
        try:
            vectors = [[float(x) for x in row] for row in rows]
        except (TypeError, ValueError) as exc:
            # A row that is None, a scalar or holds non-numbers is a bad reply, not a crash.
            logger.warning("embedding model returned non-numeric data (%s)", type(exc).__name__)
            raise EmbeddingError(MSG_MALFORMED) from exc
        # Sizes and timing only, never the texts.
        logger.debug("embedded batch of %d in %.3f s", len(batch), time.monotonic() - started)
        self._check_vectors(vectors, expected=len(batch))
        return vectors

    def _check_vectors(self, vectors: list[list[float]], expected: int) -> None:
        if len(vectors) != expected:
            raise _reject(MSG_MALFORMED)
        size = len(vectors[0])
        for vector in vectors:
            if len(vector) != size or size == 0 or not all(math.isfinite(x) for x in vector):
                raise _reject(MSG_MALFORMED)
        # The size is cached only after the whole batch is valid. With several batches, the
        # first batch fixes it, and a later batch of another size fails even on the first call.
        if self._dimension is None:
            self._dimension = size
        elif size != self._dimension:
            raise _reject(MSG_SIZE_CHANGED)


def _reject(message: str) -> EmbeddingError:
    """Log a fixed-wording warning and return the error to raise (no data in either)."""
    logger.warning("%s", message)
    return EmbeddingError(message)


def build_embedding_client(settings: Settings, *, cache_dir: Path | None = None) -> EmbeddingClient:
    """Return the real embedder for ``settings.embedding_model``. Does not load the model.

    ``cache_dir`` is where model files are stored; it defaults to ``data/model-cache``. The
    default needs the project's ``pyproject.toml`` and raises ``ConfigError`` without it (for
    example in a non-editable install), so callers outside the repo should pass ``cache_dir``.
    """
    return FastEmbedClient(
        settings.embedding_model,
        cache_dir if cache_dir is not None else default_model_cache_dir(),
    )
