"""Tests for the embedding client (local model case, stub model, no download)."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import pytest

from agentic_rag.config import EMBEDDING_BATCH_SIZE, load_settings
from agentic_rag.embeddings import (
    EmbeddingClient,
    FastEmbedClient,
    build_embedding_client,
)
from agentic_rag.errors import EmbeddingError
from tests.fakes import FakeEmbedder

DIM = 4
# Distinctive strings: if one shows up in a message or log record, it leaked.
SECRET_TEXT = "ZEBRA-CONFIDENTIAL-PASSAGE"
SECRET_DIR = "SECRET-CACHE-FOLDER"


class StubModel:
    """Stands in for ``fastembed.TextEmbedding``; records every batch it receives."""

    def __init__(self, dim: int = DIM) -> None:
        self.dim = dim
        self.batches: list[list[str]] = []
        self.batch_sizes: list[int] = []
        self.outputs: list[Any] | None = None  # when set, returned instead of real vectors
        self.outputs_by_call: dict[int, list[Any]] = {}  # call index -> reply for that call only
        self.error: Exception | None = None
        self.error_by_call: dict[int, Exception] = {}  # call index -> error for that call only

    def embed(self, documents: Iterable[str], batch_size: int = 256) -> Iterable[Any]:
        batch = list(documents)
        call_index = len(self.batches)
        self.batches.append(batch)
        self.batch_sizes.append(batch_size)
        if call_index in self.error_by_call:
            raise self.error_by_call[call_index]
        if self.error is not None:
            raise self.error
        if call_index in self.outputs_by_call:
            return self.outputs_by_call[call_index]
        if self.outputs is not None:
            return self.outputs
        # First component encodes the text length, so order mistakes are visible.
        return [[float(len(text))] + [1.0] * (self.dim - 1) for text in batch]


class Loader:
    """Model factory that counts loads and remembers the arguments it was given."""

    def __init__(self, model: StubModel | None = None, error: Exception | None = None) -> None:
        self.model = model if model is not None else StubModel()
        self.error = error
        self.calls: list[tuple[str, str]] = []

    def __call__(self, model_name: str, cache_dir: str) -> StubModel:
        self.calls.append((model_name, cache_dir))
        if self.error is not None:
            raise self.error
        return self.model


def _client(tmp_path: Path, loader: Loader) -> FastEmbedClient:
    return FastEmbedClient("stub-model", tmp_path / "cache", model_factory=loader)


def test_one_text_returns_one_vector(tmp_path: Path) -> None:
    client = _client(tmp_path, Loader())
    vectors = client.embed(["hello"])
    assert vectors == [[5.0, 1.0, 1.0, 1.0]]
    assert len(vectors[0]) == client.dimension


@pytest.mark.parametrize(
    ("count", "expected_sizes"),
    [
        (EMBEDDING_BATCH_SIZE - 1, [EMBEDDING_BATCH_SIZE - 1]),
        (EMBEDDING_BATCH_SIZE, [EMBEDDING_BATCH_SIZE]),
        (EMBEDDING_BATCH_SIZE + 1, [EMBEDDING_BATCH_SIZE, 1]),
    ],
)
def test_batch_boundaries(tmp_path: Path, count: int, expected_sizes: list[int]) -> None:
    loader = Loader()
    texts = [f"t{i}" for i in range(count)]
    assert len(_client(tmp_path, loader).embed(texts)) == count
    assert [len(b) for b in loader.model.batches] == expected_sizes
    assert loader.model.batch_sizes == expected_sizes  # batch_size=len(batch) reaches the model


def test_bare_string_is_rejected_before_loading(tmp_path: Path) -> None:
    loader = Loader()
    with pytest.raises(TypeError, match="not a single string"):
        _client(tmp_path, loader).embed("abc")
    assert loader.calls == []


def test_many_texts_are_batched_and_keep_order(tmp_path: Path) -> None:
    loader = Loader()
    texts = ["x" * (i + 1) for i in range(EMBEDDING_BATCH_SIZE * 2 + 5)]
    vectors = _client(tmp_path, loader).embed(texts)
    assert [v[0] for v in vectors] == [float(len(t)) for t in texts]
    sizes = [len(b) for b in loader.model.batches]
    assert sizes == [EMBEDDING_BATCH_SIZE, EMBEDDING_BATCH_SIZE, 5]
    assert [t for b in loader.model.batches for t in b] == texts


def test_empty_list_returns_empty_without_loading(tmp_path: Path) -> None:
    loader = Loader()
    assert _client(tmp_path, loader).embed([]) == []
    assert loader.calls == []


@pytest.mark.parametrize("bad", ["", "   ", "\n\t"])
def test_blank_text_raises_value_error_before_loading(tmp_path: Path, bad: str) -> None:
    loader = Loader()
    with pytest.raises(ValueError, match="empty or whitespace-only"):
        _client(tmp_path, loader).embed(["fine", bad])
    assert loader.calls == []


def test_model_is_loaded_once_and_lazily(tmp_path: Path) -> None:
    loader = Loader()
    client = _client(tmp_path, loader)
    assert loader.calls == []
    client.embed(["a"])
    client.embed(["b", "c"])
    assert len(loader.calls) == 1
    assert loader.calls[0][0] == "stub-model"


def test_load_failure_is_mapped_and_chained(tmp_path: Path) -> None:
    cause = OSError(f"cannot open {SECRET_DIR}")
    client = _client(tmp_path, Loader(error=cause))
    with pytest.raises(EmbeddingError) as info:
        client.embed(["a"])
    assert str(info.value) == "could not load the embedding model"
    assert info.value.__cause__ is cause
    assert SECRET_DIR not in str(info.value)


def test_factory_gets_the_cache_dir_and_it_is_created(tmp_path: Path) -> None:
    loader = Loader()
    cache = tmp_path / "nested" / "cache"
    FastEmbedClient("stub-model", cache, model_factory=loader).embed(["a"])
    assert loader.calls == [("stub-model", str(cache))]
    assert cache.is_dir()


def test_cache_dir_that_cannot_be_created_maps_to_load_error(tmp_path: Path) -> None:
    blocker = tmp_path / "a-file"
    blocker.write_text("not a folder", encoding="utf-8")
    loader = Loader()
    client = FastEmbedClient("stub-model", blocker / "cache", model_factory=loader)
    with pytest.raises(EmbeddingError) as info:
        client.embed(["a"])
    assert str(info.value) == "could not load the embedding model"
    assert loader.calls == []


def test_load_is_retried_after_a_failed_load(tmp_path: Path) -> None:
    loader = Loader(error=OSError("offline"))
    client = _client(tmp_path, loader)
    with pytest.raises(EmbeddingError):
        client.embed(["a"])
    loader.error = None
    assert len(client.embed(["a"])) == 1
    assert len(loader.calls) == 2


def test_model_failure_is_mapped_and_chained(tmp_path: Path) -> None:
    loader = Loader()
    cause = RuntimeError(f"onnx exploded on {SECRET_TEXT}")
    loader.model.error = cause
    with pytest.raises(EmbeddingError) as info:
        _client(tmp_path, loader).embed([SECRET_TEXT])
    assert str(info.value) == "the embedding model failed"
    assert info.value.__cause__ is cause


@pytest.mark.parametrize(
    "outputs",
    [
        [[1.0, 2.0]],  # count mismatch: one vector for two texts
        [[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]],  # count mismatch: too many
        [[1.0, 2.0], [1.0]],  # different lengths
        [[1.0, math.nan], [1.0, 2.0]],  # NaN
        [[1.0, math.inf], [1.0, 2.0]],  # infinity
        [[1.0, -math.inf], [1.0, 2.0]],  # negative infinity
        [[], []],  # zero-length vectors
        [None, [1.0, 2.0]],  # a row that is None
        [5.0, [1.0, 2.0]],  # a row that is a scalar
        [[1.0, None], [1.0, 2.0]],  # a None element
        [["abc", 1.0], [1.0, 2.0]],  # a non-numeric element
    ],
)
def test_malformed_reply_is_rejected(tmp_path: Path, outputs: list[Any]) -> None:
    loader = Loader()
    loader.model.outputs = outputs
    with pytest.raises(EmbeddingError) as info:
        _client(tmp_path, loader).embed(["one", "two"])
    assert str(info.value) == "malformed reply from the embedding model"


def test_malformed_reply_in_a_later_batch_is_rejected(tmp_path: Path) -> None:
    loader = Loader()
    loader.model.outputs_by_call[1] = [[1.0, math.nan, 1.0, 1.0]]
    texts = [f"t{i}" for i in range(EMBEDDING_BATCH_SIZE + 1)]
    with pytest.raises(EmbeddingError) as info:
        _client(tmp_path, loader).embed(texts)
    assert str(info.value) == "malformed reply from the embedding model"


def test_model_failure_in_a_later_batch_is_mapped(tmp_path: Path) -> None:
    loader = Loader()
    loader.model.error_by_call[1] = RuntimeError("late failure")
    texts = [f"t{i}" for i in range(EMBEDDING_BATCH_SIZE + 1)]
    with pytest.raises(EmbeddingError) as info:
        _client(tmp_path, loader).embed(texts)
    assert str(info.value) == "the embedding model failed"


def test_size_change_in_a_later_batch_keeps_the_first_size(tmp_path: Path) -> None:
    loader = Loader()
    loader.model.outputs_by_call[1] = [[1.0] * (DIM + 1)]
    client = _client(tmp_path, loader)
    texts = [f"t{i}" for i in range(EMBEDDING_BATCH_SIZE + 1)]
    with pytest.raises(EmbeddingError) as info:
        client.embed(texts)  # the very first call: batch 1 fixes the size, batch 2 differs
    assert str(info.value) == "embedding size changed"
    assert client.dimension == DIM


def test_failed_probe_leaves_the_client_usable(tmp_path: Path) -> None:
    loader = Loader()
    loader.model.error_by_call[0] = RuntimeError("first call fails")
    client = _client(tmp_path, loader)
    with pytest.raises(EmbeddingError):
        _ = client.dimension
    assert client.dimension == DIM  # the second probe succeeds
    assert len(client.embed(["ok"])) == 1


def test_reading_dimension_first_makes_one_probe_call(tmp_path: Path) -> None:
    loader = Loader()
    client = _client(tmp_path, loader)
    assert client.dimension == DIM
    assert len(loader.model.batches) == 1
    assert client.dimension == DIM
    client.embed(["real text"])
    assert len(loader.model.batches) == 2  # the probe, then the real call; no second probe


def test_dimension_comes_from_the_first_reply_without_a_probe(tmp_path: Path) -> None:
    loader = Loader()
    client = _client(tmp_path, loader)
    client.embed(["a"])
    assert client.dimension == DIM
    assert len(loader.model.batches) == 1


def test_size_change_between_replies_is_rejected(tmp_path: Path) -> None:
    loader = Loader()
    client = _client(tmp_path, loader)
    client.embed(["a"])
    loader.model.dim = DIM + 1
    with pytest.raises(EmbeddingError) as info:
        client.embed(["b"])
    assert str(info.value) == "embedding size changed"


def test_failed_first_call_does_not_cache_a_dimension(tmp_path: Path) -> None:
    loader = Loader()
    loader.model.outputs = [[1.0], [1.0, 2.0]]
    client = _client(tmp_path, loader)
    with pytest.raises(EmbeddingError):
        client.embed(["a", "b"])
    loader.model.outputs = None
    assert client.dimension == DIM


def test_no_text_or_path_in_messages_or_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    cache = tmp_path / SECRET_DIR
    ok = FastEmbedClient("stub-model", cache, model_factory=Loader())
    ok.embed([SECRET_TEXT])

    failing = Loader()
    failing.model.error = RuntimeError("boom")
    broken = FastEmbedClient("stub-model", cache, model_factory=failing)
    with pytest.raises(EmbeddingError) as info:
        broken.embed([SECRET_TEXT])

    unloadable = FastEmbedClient(
        "stub-model", cache, model_factory=Loader(error=OSError("no network"))
    )
    with pytest.raises(EmbeddingError) as info2:
        unloadable.embed([SECRET_TEXT])

    assert caplog.records, "expected the client to log at DEBUG/INFO"
    # Scan the whole record (message, args, exc_info), not only the formatted message.
    blob = " ".join(str(r.__dict__) for r in caplog.records)
    blob += str(info.value) + str(info2.value)
    assert SECRET_TEXT not in blob
    assert SECRET_DIR not in blob
    assert "boom" not in blob  # raw exception text stays out of the logs too
    assert "no network" not in blob


def test_each_failure_kind_logs_one_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    unloadable = _client(tmp_path, Loader(error=OSError("x")))
    with pytest.raises(EmbeddingError):
        unloadable.embed(["a"])
    crashing = Loader()
    crashing.model.error = RuntimeError("x")
    with pytest.raises(EmbeddingError):
        _client(tmp_path, crashing).embed(["a"])
    bad = Loader()
    bad.model.outputs = [[math.nan] * DIM]
    with pytest.raises(EmbeddingError):
        _client(tmp_path, bad).embed(["a"])
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == [
        "embedding model load failed (OSError)",
        "embedding model call failed (RuntimeError)",
        "malformed reply from the embedding model",
    ]


def test_fake_embedder_satisfies_the_protocol() -> None:
    # The annotation is the test: `mypy src tests/test_embeddings.py` fails if the shapes differ.
    client: EmbeddingClient = FakeEmbedder()
    assert client.model_name == "fake-embedder"
    assert client.dimension == 64
    assert len(client.embed(["a b"])) == 1


def test_fast_embed_client_satisfies_the_protocol(tmp_path: Path) -> None:
    client: EmbeddingClient = _client(tmp_path, Loader())
    assert client.model_name == "stub-model"


def test_build_embedding_client_does_not_load_the_model(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    env = {
        "LLM_API_KEY": "test-key",
        "MODEL_NAME": "test-model",
        "EMBEDDING_MODEL": "test-embed-model",
        "CORPUS_DIR": str(corpus),
        "INDEX_DIR": str(tmp_path / "index"),
    }
    cache = tmp_path / "cache"
    client = build_embedding_client(load_settings(env), cache_dir=cache)
    assert client.model_name == "test-embed-model"
    assert not cache.exists()  # nothing was created or downloaded yet


def test_build_uses_the_default_cache_dir_when_none_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    default = tmp_path / "default-cache"
    monkeypatch.setattr("agentic_rag.embeddings.default_model_cache_dir", lambda: default)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    env = {
        "LLM_API_KEY": "test-key",
        "MODEL_NAME": "test-model",
        "EMBEDDING_MODEL": "test-embed-model",
        "CORPUS_DIR": str(corpus),
        "INDEX_DIR": str(tmp_path / "index"),
    }
    client = build_embedding_client(load_settings(env))
    assert isinstance(client, FastEmbedClient)
    assert client._cache_dir == default
    assert not default.exists()  # building never touches the disk


def test_sequence_input_types_are_accepted(tmp_path: Path) -> None:
    texts: Sequence[str] = ("a", "bb")
    assert len(_client(tmp_path, Loader()).embed(texts)) == 2


@pytest.mark.live
def test_live_real_model_smoke(tmp_path: Path) -> None:
    """Downloads the real model (about 63 MB) on first run. Opt in with `-m live`."""
    client = FastEmbedClient("BAAI/bge-small-en-v1.5", tmp_path / "cache")
    vectors = client.embed(["How do I reset my password?"])
    assert client.dimension == 384
    assert len(vectors) == 1
    assert all(math.isfinite(x) for x in vectors[0])
