"""Configuration loading and validation for agentic_rag."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import SplitResult, urlsplit

from dotenv import dotenv_values

from agentic_rag.errors import ConfigError

DEFAULT_MAX_ITERATIONS = 10
DEFAULT_MAX_SEARCHES = 5
# TOP_K and the chunk settings were measured on 2026-12-22 (docs/retrieval-decisions.md).
DEFAULT_TOP_K = 5
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_MAX_CHUNK_CHARS = 1000
DEFAULT_MAX_OBSERVATION_CHARS = 8_000
DEFAULT_MAX_INGEST_FILE_BYTES = 10 * 1024 * 1024
DEFAULT_MAX_PDF_PAGES = 200
DEFAULT_LLM_TIMEOUT_SECONDS = 30.0
DEFAULT_LLM_MAX_RETRIES = 2
DEFAULT_LLM_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_EMBEDDING_TIMEOUT_SECONDS = 30.0
DEFAULT_EMBEDDING_MAX_RETRIES = 2
DEFAULT_MAX_RESPONSE_BYTES = 5 * 1024 * 1024

# Texts per call into the embedding model. A module constant, not an env setting: it only trades
# memory for speed, and the right value depends on the model, not on the user's deployment.
EMBEDDING_BATCH_SIZE = 32

# Longest query the model may send to search_documents. A module constant, not an env setting;
# it bounds model-written text (provisional value).
MAX_QUERY_CHARS = 500

# Upper bounds for the LLM retry and timeout settings. Module constants, not env settings: they
# guard against a typo (LLM_MAX_RETRIES=100000, LLM_TIMEOUT_SECONDS=1e10), which would otherwise
# mean hours of retrying or an OverflowError from the socket layer, not a sensible choice.
MAX_LLM_MAX_RETRIES = 10
MAX_LLM_TIMEOUT_SECONDS = 600.0


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings for agentic_rag."""

    # repr=False on every field that holds a secret, a host path or a deployment-specific name,
    # so logging ``%r`` of Settings can never leak an API key or an absolute path.
    llm_api_key: str = field(repr=False)
    llm_base_url: str = field(repr=False)
    embedding_api_key: str | None = field(repr=False)
    model_name: str = field(repr=False)
    embedding_model: str = field(repr=False)
    corpus_dir: Path = field(repr=False)
    index_dir: Path = field(repr=False)
    max_iterations: int
    max_searches: int
    top_k: int
    chunk_size: int
    chunk_overlap: int
    max_chunk_chars: int
    max_observation_chars: int
    max_ingest_file_bytes: int
    max_pdf_pages: int
    llm_timeout_seconds: float
    llm_max_retries: int
    embedding_timeout_seconds: float
    embedding_max_retries: int
    max_response_bytes: int


def _find_project_root() -> Path:
    """Locate the project root by walking up from this file to pyproject.toml."""
    current = Path(__file__).resolve().parent
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise ConfigError("Could not locate project root containing pyproject.toml.")


def default_model_cache_dir() -> Path:
    """Return the default folder for downloaded embedding model files (``data/model-cache``).

    It lives under the git-ignored ``data/`` folder, not the temp folder, so Windows cleanup
    cannot remove a 60 MB model between runs.
    """
    return _find_project_root() / "data" / "model-cache"


def _require_str(env: Mapping[str, str], name: str) -> str:
    """Return a required non-empty string from env or raise ConfigError."""
    raw = env.get(name)
    if raw is None or not raw.strip():
        raise ConfigError(f"Missing or empty required configuration variable: {name}.")
    return raw.strip()


def _parse_base_url(env: Mapping[str, str], name: str, default: str) -> str:
    """Return a validated https base URL (no trailing slash) or raise ConfigError.

    The API key and the prompt (which holds retrieved document text) are sent to this URL, so it
    must be https, name a host, and carry no credentials, query string or fragment (the client
    appends a path, which a query string would break). The value is never echoed in the error.
    """
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    candidate = raw.strip().rstrip("/")
    message = f"Configuration variable {name} must be an https URL without credentials or query."
    parts: SplitResult | None
    try:
        parts = urlsplit(candidate)
        parts.port  # noqa: B018  # raises ValueError for a malformed port
    except ValueError:
        # Raised below, outside this block: the ValueError text can hold part of the URL, and
        # `raise ... from None` inside the block would still leave it reachable as __context__.
        parts = None
    # What the netloc must be once the parser has split it into host and port. Any difference
    # means the parser read it differently from how httpx will ("https://[::1]evil.com" splits as
    # host "::1", port None, but is not a host and port at all).
    expected_netloc = ""
    if parts is not None:
        host = parts.hostname or ""
        expected_netloc = f"[{host}]" if ":" in host else host
        if parts.port is not None:
            expected_netloc += f":{parts.port}"
    if (
        parts is None
        or parts.scheme != "https"
        or parts.netloc.lower() != expected_netloc
        or not parts.hostname
        or parts.netloc.endswith(":")  # an empty port
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
        or "?" in candidate
        or "#" in candidate
        or "\\" in candidate
        or not candidate.isascii()
        or any(char.isspace() or not char.isprintable() for char in candidate)
    ):
        raise ConfigError(message)
    return candidate


def _parse_int(
    env: Mapping[str, str],
    name: str,
    default: int,
    *,
    allow_zero: bool = False,
    maximum: int | None = None,
) -> int:
    """Parse an integer setting from env, enforcing positivity (or >= 0) and an optional cap."""
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default  # a blank override means "not set", like an empty EMBEDDING_API_KEY
    value: int | None
    try:
        value = int(raw.strip())
    except ValueError:
        # Raised below, outside this block: the ValueError text embeds the raw value, and even
        # `from None` would leave it reachable as __context__.
        value = None
    if value is None:
        raise ConfigError(f"Configuration variable {name} must be an integer.")
    minimum = 0 if allow_zero else 1
    if value < minimum:
        comparator = "non-negative" if allow_zero else "positive"
        raise ConfigError(f"Configuration variable {name} must be {comparator}.")
    if maximum is not None and value > maximum:
        raise ConfigError(f"Configuration variable {name} must be at most {maximum}.")
    return value


def _parse_float(
    env: Mapping[str, str], name: str, default: float, *, maximum: float | None = None
) -> float:
    """Parse a positive finite float setting from env, with an optional cap."""
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    parsed: float | None
    try:
        parsed = float(raw.strip())
    except ValueError:
        parsed = None  # raised below, outside the block (see _parse_int)
    if parsed is None:
        raise ConfigError(f"Configuration variable {name} must be a number.")
    value = parsed
    if not math.isfinite(value) or value <= 0.0:
        raise ConfigError(f"Configuration variable {name} must be a positive finite number.")
    if maximum is not None and value > maximum:
        raise ConfigError(f"Configuration variable {name} must be at most {maximum:g}.")
    return value


def _norm_path(path: Path) -> Path:
    """Return a resolved, case-normalized Path for safe cross-platform comparisons."""
    return Path(os.path.normcase(str(path.resolve())))


def _resolve_dir(raw: str, project_root: Path, name: str) -> Path:
    """Resolve a directory path against project_root if relative.

    Filesystem errors (NUL bytes, symlink loops, permissions) become a ConfigError that names
    only the variable: their text would carry an absolute host path.
    """
    try:
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = project_root / candidate
        return candidate.resolve()
    except (OSError, ValueError, RuntimeError):
        raise ConfigError(f"{name} could not be resolved to a valid path.") from None


def _home_norm() -> Path:
    """Return the normalised user home folder, or raise ConfigError if it is unknown."""
    try:
        return _norm_path(Path.home())
    except (OSError, ValueError, RuntimeError):
        raise ConfigError("The user home folder could not be determined.") from None


def _validate_corpus_dir(corpus_dir: Path, home_norm: Path) -> None:
    """Validate that CORPUS_DIR is an existing, safe directory."""
    try:
        is_dir = corpus_dir.is_dir()
    except (OSError, ValueError):
        raise ConfigError("CORPUS_DIR could not be inspected.") from None
    if not is_dir:
        raise ConfigError("CORPUS_DIR must point to an existing directory.")
    if corpus_dir == corpus_dir.parent:
        raise ConfigError("CORPUS_DIR cannot be a filesystem root.")
    if _norm_path(corpus_dir) == home_norm:
        raise ConfigError("CORPUS_DIR cannot be the user home directory.")


def _validate_index_dir(
    index_dir: Path,
    corpus_dir: Path,
    project_root: Path,
    home_norm: Path,
) -> None:
    """Validate that INDEX_DIR is safe and does not overlap CORPUS_DIR.

    Ingestion replaces the index on every full rebuild, so INDEX_DIR may not be, or contain,
    a filesystem root, the user home folder or the project root.
    """
    try:
        is_file_like = index_dir.exists() and not index_dir.is_dir()
    except (OSError, ValueError):
        raise ConfigError("INDEX_DIR could not be inspected.") from None
    if is_file_like:
        raise ConfigError("INDEX_DIR must not point to an existing file.")
    if index_dir == index_dir.parent:
        raise ConfigError("INDEX_DIR cannot be a filesystem root.")
    norm_index = _norm_path(index_dir)
    norm_project = _norm_path(project_root)
    if norm_index == home_norm or home_norm.is_relative_to(norm_index):
        raise ConfigError("INDEX_DIR cannot be, or contain, the user home directory.")
    if norm_index == norm_project or norm_project.is_relative_to(norm_index):
        raise ConfigError("INDEX_DIR cannot be, or contain, the project root.")

    norm_corpus = _norm_path(corpus_dir)
    if (
        norm_index == norm_corpus
        or norm_index.is_relative_to(norm_corpus)
        or norm_corpus.is_relative_to(norm_index)
    ):
        raise ConfigError("INDEX_DIR and CORPUS_DIR must not overlap or contain each other.")


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Load, validate, and return immutable Settings from env or .env + os.environ.

    With ``env=None`` the process environment wins over ``.env`` (even when its value is empty);
    with an explicit mapping nothing else is read. Raises ConfigError only.
    """
    project_root = _find_project_root()

    if env is None:
        try:
            # interpolate=False: a value containing "${...}" (e.g. an API key) must stay verbatim.
            raw_dotenv = dotenv_values(project_root / ".env", interpolate=False)
        except (OSError, UnicodeDecodeError):
            # Do not chain: the original error text can carry the absolute path of .env.
            raise ConfigError(".env could not be read.") from None
        dotenv_map = {k: v for k, v in raw_dotenv.items() if v is not None}
        source: Mapping[str, str] = {**dotenv_map, **os.environ}
    else:
        source = env

    llm_api_key = _require_str(source, "LLM_API_KEY")
    llm_base_url = _parse_base_url(source, "LLM_BASE_URL", DEFAULT_LLM_BASE_URL)
    raw_emb_key = source.get("EMBEDDING_API_KEY")
    embedding_api_key = raw_emb_key.strip() if raw_emb_key and raw_emb_key.strip() else None
    model_name = _require_str(source, "MODEL_NAME")
    embedding_model = _require_str(source, "EMBEDDING_MODEL")
    raw_corpus_dir = _require_str(source, "CORPUS_DIR")
    raw_index_dir = _require_str(source, "INDEX_DIR")

    max_iterations = _parse_int(source, "MAX_ITERATIONS", DEFAULT_MAX_ITERATIONS)
    max_searches = _parse_int(source, "MAX_SEARCHES", DEFAULT_MAX_SEARCHES)
    top_k = _parse_int(source, "TOP_K", DEFAULT_TOP_K)
    chunk_size = _parse_int(source, "CHUNK_SIZE", DEFAULT_CHUNK_SIZE)
    chunk_overlap = _parse_int(source, "CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP, allow_zero=True)
    max_chunk_chars = _parse_int(source, "MAX_CHUNK_CHARS", DEFAULT_MAX_CHUNK_CHARS)
    max_observation_chars = _parse_int(
        source, "MAX_OBSERVATION_CHARS", DEFAULT_MAX_OBSERVATION_CHARS
    )
    max_ingest_file_bytes = _parse_int(
        source, "MAX_INGEST_FILE_BYTES", DEFAULT_MAX_INGEST_FILE_BYTES
    )
    max_pdf_pages = _parse_int(source, "MAX_PDF_PAGES", DEFAULT_MAX_PDF_PAGES)
    llm_timeout_seconds = _parse_float(
        source, "LLM_TIMEOUT_SECONDS", DEFAULT_LLM_TIMEOUT_SECONDS, maximum=MAX_LLM_TIMEOUT_SECONDS
    )
    llm_max_retries = _parse_int(
        source,
        "LLM_MAX_RETRIES",
        DEFAULT_LLM_MAX_RETRIES,
        allow_zero=True,
        maximum=MAX_LLM_MAX_RETRIES,
    )
    embedding_timeout_seconds = _parse_float(
        source, "EMBEDDING_TIMEOUT_SECONDS", DEFAULT_EMBEDDING_TIMEOUT_SECONDS
    )
    embedding_max_retries = _parse_int(
        source, "EMBEDDING_MAX_RETRIES", DEFAULT_EMBEDDING_MAX_RETRIES, allow_zero=True
    )

    if chunk_overlap >= chunk_size:
        raise ConfigError("CHUNK_OVERLAP must be less than CHUNK_SIZE.")
    if max_chunk_chars > max_observation_chars:
        raise ConfigError("MAX_CHUNK_CHARS must not exceed MAX_OBSERVATION_CHARS.")

    corpus_dir = _resolve_dir(raw_corpus_dir, project_root, "CORPUS_DIR")
    index_dir = _resolve_dir(raw_index_dir, project_root, "INDEX_DIR")
    home_norm = _home_norm()

    _validate_corpus_dir(corpus_dir, home_norm)
    _validate_index_dir(index_dir, corpus_dir, project_root, home_norm)

    return Settings(
        llm_api_key=llm_api_key,
        llm_base_url=llm_base_url,
        embedding_api_key=embedding_api_key,
        model_name=model_name,
        embedding_model=embedding_model,
        corpus_dir=corpus_dir,
        index_dir=index_dir,
        max_iterations=max_iterations,
        max_searches=max_searches,
        top_k=top_k,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        max_chunk_chars=max_chunk_chars,
        max_observation_chars=max_observation_chars,
        max_ingest_file_bytes=max_ingest_file_bytes,
        max_pdf_pages=max_pdf_pages,
        llm_timeout_seconds=llm_timeout_seconds,
        llm_max_retries=llm_max_retries,
        embedding_timeout_seconds=embedding_timeout_seconds,
        embedding_max_retries=embedding_max_retries,
        max_response_bytes=DEFAULT_MAX_RESPONSE_BYTES,
    )
