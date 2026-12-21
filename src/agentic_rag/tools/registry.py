"""Tool registry: schema validation, execution, and error normalization."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft202012Validator, SchemaError
from jsonschema.exceptions import ValidationError

from agentic_rag.errors import (
    EmbeddingError,
    InvalidArgumentsError,
    RetrievalIndexError,
    ToolError,
    ToolExecutionError,
    UnknownToolError,
)
from agentic_rag.logtext import safe_log_text
from agentic_rag.models import ToolSchema

logger = logging.getLogger(__name__)

ToolFunction = Callable[[dict[str, Any]], str]

INDEX_UNAVAILABLE_MESSAGE = "the document index is not available"
EMBEDDING_UNAVAILABLE_MESSAGE = "the search service is not available"
MAX_TOOL_NAME_LOG_CHARS = 64
MAX_PATH_LOG_CHARS = 64


@dataclass(frozen=True, slots=True)
class _RegisteredTool:
    schema: ToolSchema
    function: ToolFunction
    validator: Draft202012Validator
    reset: Callable[[], None] | None


_PathKey = tuple[int, int, str]


def _path_key(parts: Iterable[object]) -> tuple[_PathKey, ...]:
    """Sort key for a path: array indexes compare numerically, names alphabetically."""
    return tuple((0, part, "") if type(part) is int else (1, 0, str(part)) for part in parts)


def _missing_required(err: ValidationError) -> list[str]:
    """Names from a failed ``required`` keyword that are absent, alphabetically sorted."""
    if not isinstance(err.validator_value, list) or not isinstance(err.instance, dict):
        return []
    return sorted(
        prop for prop in err.validator_value if isinstance(prop, str) and prop not in err.instance
    )


def _unexpected_keys(err: ValidationError) -> list[str]:
    """Keys a failed ``additionalProperties`` rejected, used only to order errors.

    The names are never put in a message. With ``patternProperties`` present the exact set
    is not worked out here, so the error keeps its parent path.
    """
    schema, instance = err.schema, err.instance
    if not isinstance(schema, dict) or not isinstance(instance, dict):
        return []
    if "patternProperties" in schema:
        return []
    props = schema.get("properties")
    declared = props if isinstance(props, dict) else {}
    return sorted(str(key) for key in instance if key not in declared)


def _error_sort_key(err: ValidationError) -> tuple[tuple[_PathKey, ...], str]:
    """Order errors by argument path, so the reported error is deterministic.

    A missing required property or a rejected extra key belongs to the argument it names,
    not to its parent object, so that name is appended to the path for ordering.
    """
    keyword = str(err.validator)
    names: list[str] = []
    if keyword == "required":
        names = _missing_required(err)
    elif keyword == "additionalProperties":
        names = _unexpected_keys(err)
    return (_path_key([*err.absolute_path, *names[:1]]), keyword)


def _format_path(
    err: ValidationError, root_schema: dict[str, Any], root_instance: dict[str, Any]
) -> str:
    """Render the failing instance path using only names the schema declares.

    The instance path holds keys the model chose (for example under
    ``additionalProperties: {...}``). Those must never reach a model-visible message, so a
    segment is shown only when it is an array index into a list or a declared property
    name of an object; anything else becomes ``*``.
    """
    parts: list[str] = []
    schema: Any = root_schema
    instance: Any = root_instance
    for part in err.absolute_path:
        if type(part) is int and isinstance(instance, list) and 0 <= part < len(instance):
            parts.append(str(part))
            items = schema.get("items") if isinstance(schema, dict) else None
            schema = items if isinstance(items, dict) else {}
            instance = instance[part]
            continue
        props = schema.get("properties") if isinstance(schema, dict) else None
        if (
            isinstance(part, str)
            and isinstance(instance, dict)
            and isinstance(props, dict)
            and part in props
        ):
            parts.append(part)
            schema = props[part]
            instance = instance.get(part)
        else:
            parts.append("*")
            schema = {}
            instance = None
    return safe_log_text(".".join(parts), MAX_PATH_LOG_CHARS)


def _format_validation_detail(
    err: ValidationError, root_schema: dict[str, Any], root_instance: dict[str, Any]
) -> str:
    """Build a value-free error detail from the failing keyword and a sanitized path."""
    keyword = str(err.validator)
    path = _format_path(err, root_schema, root_instance)

    if keyword == "required":
        missing = _missing_required(err)
        if missing:
            qualified = f"{path}.{missing[0]}" if path else missing[0]
            return f"'{qualified}' is a required property"
        return f"'{path}' violates 'required'" if path else "violates 'required'"

    if keyword == "additionalProperties":
        return f"unexpected argument in '{path}'" if path else "unexpected argument"

    return f"'{path}' violates '{keyword}'" if path else f"violates '{keyword}'"


class ToolRegistry:
    """Stores tool schemas and functions, validates arguments, and normalizes errors."""

    def __init__(self) -> None:
        self._tools: dict[str, _RegisteredTool] = {}

    def register(
        self,
        schema: ToolSchema,
        function: ToolFunction,
        *,
        reset: Callable[[], None] | None = None,
    ) -> None:
        """Register a tool schema and its callable."""
        if schema.name in self._tools:
            raise ValueError(f"duplicate tool name: {schema.name!r}")

        # A boolean schema is valid JSON schema, but a tool needs an object schema, and
        # `.get` below would fail with AttributeError on one.
        if not isinstance(schema.parameters, dict):
            raise ValueError(f"tool schema {schema.name!r} must have 'type': 'object'")

        try:
            Draft202012Validator.check_schema(schema.parameters)
        except SchemaError as exc:
            raise ValueError(f"invalid tool schema for {schema.name!r}") from exc

        if schema.parameters.get("type") != "object":
            raise ValueError(f"tool schema {schema.name!r} must have 'type': 'object'")

        validator = Draft202012Validator(schema.parameters)
        self._tools[schema.name] = _RegisteredTool(
            schema=schema,
            function=function,
            validator=validator,
            reset=reset,
        )

    def schemas(self) -> tuple[ToolSchema, ...]:
        """Return registered tool schemas in registration order."""
        return tuple(entry.schema for entry in self._tools.values())

    def names(self) -> tuple[str, ...]:
        """Return registered tool names in registration order."""
        return tuple(self._tools.keys())

    def begin_question(self) -> None:
        """Invoke per-question reset callbacks in registration order."""
        for entry in self._tools.values():
            if entry.reset is not None:
                entry.reset()

    def execute(self, name: str, arguments: object) -> str:
        """Validate arguments, run the named tool, and normalize any failure."""
        start = time.perf_counter()
        log_name = (
            safe_log_text(name, MAX_TOOL_NAME_LOG_CHARS)
            if isinstance(name, str)
            else "<non-string>"
        )
        outcome = "ok"

        try:
            if not isinstance(name, str):
                raise UnknownToolError("unknown tool")

            entry = self._tools.get(name)
            if entry is None:
                raise UnknownToolError(f"unknown tool '{log_name}'")

            if not isinstance(arguments, dict):
                raise InvalidArgumentsError("arguments must be a JSON object")

            # The validator can raise on its own (unresolvable $ref, patternProperties with
            # a non-str key, RecursionError). Those are model-triggerable, so they must
            # become a ToolError with a fixed message, not crash the agent loop.
            try:
                # min() picks the same error as sorted()[0] without building a sorted copy.
                first_error = min(
                    entry.validator.iter_errors(arguments), key=_error_sort_key, default=None
                )
                detail = (
                    None
                    if first_error is None
                    else _format_validation_detail(first_error, entry.schema.parameters, arguments)
                )
            except Exception as exc:
                # Usually a schema bug (for example a dangling $ref). Log the class only, so
                # the developer sees it; the model just gets a generic invalid-arguments error.
                logger.warning(
                    "argument validation raised for tool=%r: %s", log_name, type(exc).__name__
                )
                raise InvalidArgumentsError(f"invalid arguments for '{log_name}'") from exc
            if detail is not None:
                raise InvalidArgumentsError(f"invalid arguments for '{log_name}': {detail}")

            args_copy = dict(arguments)
            try:
                result = entry.function(args_copy)
            except ToolError:
                raise
            except RetrievalIndexError as exc:
                raise ToolExecutionError(INDEX_UNAVAILABLE_MESSAGE) from exc
            except EmbeddingError as exc:
                raise ToolExecutionError(EMBEDDING_UNAVAILABLE_MESSAGE) from exc
            except Exception as exc:
                raise ToolExecutionError(
                    f"tool '{log_name}' failed ({type(exc).__name__})"
                ) from exc

            if not isinstance(result, str):
                raise ToolExecutionError(f"tool '{log_name}' returned a non-text result")

            return result
        except BaseException as exc:
            # Only record the outcome class for the log line; the exception is re-raised, so
            # KeyboardInterrupt and friends still propagate and are not swallowed.
            outcome = type(exc).__name__
            raise
        finally:
            duration_ms = (time.perf_counter() - start) * 1000.0
            logger.debug(
                "tool=%r outcome=%s duration_ms=%.2f",
                log_name,
                outcome,
                duration_ms,
            )
