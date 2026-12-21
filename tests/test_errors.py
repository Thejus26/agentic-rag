"""Tests for the agentic_rag exception hierarchy."""

from __future__ import annotations

import ast
import builtins
import copy
import inspect
import pickle
from pathlib import Path

import pytest

from agentic_rag import errors
from agentic_rag.errors import (
    APIError,
    ConfigError,
    EmbeddingError,
    IngestError,
    InvalidArgumentsError,
    LLMError,
    LLMTimeoutError,
    MaxIterationsError,
    RagError,
    RateLimitError,
    RetrievalIndexError,
    ToolError,
    ToolExecutionError,
    UnknownToolError,
)

ALL_ERROR_CLASSES = [
    RagError,
    ToolError,
    UnknownToolError,
    InvalidArgumentsError,
    ToolExecutionError,
    LLMError,
    APIError,
    RateLimitError,
    LLMTimeoutError,
    EmbeddingError,
    IngestError,
    RetrievalIndexError,
    MaxIterationsError,
    ConfigError,
]


def test_inheritance_tree() -> None:
    assert issubclass(RagError, Exception)
    assert issubclass(ToolError, RagError)
    assert issubclass(UnknownToolError, ToolError)
    assert issubclass(InvalidArgumentsError, ToolError)
    assert issubclass(ToolExecutionError, ToolError)

    assert issubclass(LLMError, RagError)
    assert issubclass(APIError, LLMError)
    assert issubclass(RateLimitError, LLMError)
    assert issubclass(LLMTimeoutError, LLMError)

    assert issubclass(EmbeddingError, RagError)
    assert issubclass(IngestError, RagError)
    assert issubclass(RetrievalIndexError, RagError)
    assert not issubclass(RetrievalIndexError, ToolError)

    assert issubclass(MaxIterationsError, RagError)
    assert issubclass(ConfigError, RagError)


def test_no_builtin_exception_name_collisions() -> None:
    builtin_names = set(dir(builtins))
    defined_classes = [
        name
        for name, obj in inspect.getmembers(errors, inspect.isclass)
        if obj.__module__ == errors.__name__
    ]
    assert set(defined_classes) == {cls.__name__ for cls in ALL_ERROR_CLASSES}
    for name in defined_classes:
        assert name not in builtin_names


@pytest.mark.parametrize("exc_cls", ALL_ERROR_CLASSES)
def test_every_class_has_one_line_docstring(exc_cls: type[RagError]) -> None:
    doc = exc_cls.__doc__
    assert doc is not None
    stripped = doc.strip()
    assert stripped
    assert "\n" not in stripped


def test_max_iterations_error_stores_iterations() -> None:
    err = MaxIterationsError(10)
    assert err.iterations == 10
    assert "10" in str(err)


def test_max_iterations_error_survives_copy_and_pickle() -> None:
    err = MaxIterationsError(7)
    for clone in (copy.copy(err), pickle.loads(pickle.dumps(err))):  # noqa: S301
        assert isinstance(clone, MaxIterationsError)
        assert clone.iterations == 7
        assert str(clone) == str(err)


def test_errors_module_imports_nothing_from_the_package() -> None:
    tree = ast.parse(Path(errors.__file__ or "").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert not any(alias.name.startswith("agentic_rag") for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            # level > 0 is a relative import, which would also reach into the package
            assert node.level == 0
            assert not (node.module or "").startswith("agentic_rag")


@pytest.mark.parametrize("exc_cls", ALL_ERROR_CLASSES)
def test_raise_from_preserves_cause(exc_cls: type[RagError]) -> None:
    cause = ValueError("underlying failure")
    with pytest.raises(exc_cls) as exc_info:
        if exc_cls is MaxIterationsError:
            raise MaxIterationsError(5) from cause
        raise exc_cls("boom") from cause
    assert exc_info.value.__cause__ is cause
