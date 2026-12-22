"""Tests for configuration loading and validation."""

from __future__ import annotations

import dataclasses
import os
import traceback
from pathlib import Path

import pytest

from agentic_rag import config
from agentic_rag.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBEDDING_MAX_RETRIES,
    DEFAULT_EMBEDDING_TIMEOUT_SECONDS,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MAX_RETRIES,
    DEFAULT_LLM_TIMEOUT_SECONDS,
    DEFAULT_MAX_CHUNK_CHARS,
    DEFAULT_MAX_INGEST_FILE_BYTES,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_MAX_OBSERVATION_CHARS,
    DEFAULT_MAX_PDF_PAGES,
    DEFAULT_MAX_RESPONSE_BYTES,
    DEFAULT_MAX_SEARCHES,
    DEFAULT_TOP_K,
    MAX_LLM_MAX_RETRIES,
    MAX_LLM_TIMEOUT_SECONDS,
    load_settings,
)
from agentic_rag.errors import ConfigError

SECRET = "sk-test-SECRET"

ALL_VARS = [
    "LLM_API_KEY",
    "LLM_BASE_URL",
    "EMBEDDING_API_KEY",
    "MODEL_NAME",
    "EMBEDDING_MODEL",
    "CORPUS_DIR",
    "INDEX_DIR",
    "MAX_ITERATIONS",
    "MAX_SEARCHES",
    "TOP_K",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "MAX_CHUNK_CHARS",
    "MAX_OBSERVATION_CHARS",
    "MAX_INGEST_FILE_BYTES",
    "MAX_PDF_PAGES",
    "LLM_TIMEOUT_SECONDS",
    "LLM_MAX_RETRIES",
    "EMBEDDING_TIMEOUT_SECONDS",
    "EMBEDDING_MAX_RETRIES",
]


@pytest.fixture(autouse=True)
def _sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every test its own home and project root so no ambient state leaks in.

    Layout: tmp_path/home, tmp_path/project and tmp_path/work (corpus and index live in work),
    so ``tmp_path/work`` contains the corpus but neither the home nor the project root.
    """
    home = tmp_path / "home"
    project = tmp_path / "project"
    home.mkdir()
    project.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(config, "_find_project_root", lambda: project)


def _work(tmp_path: Path) -> Path:
    return tmp_path / "work"


def _base_env(tmp_path: Path) -> dict[str, str]:
    corpus = _work(tmp_path) / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)
    index = _work(tmp_path) / "index"
    return {
        "LLM_API_KEY": SECRET,
        "MODEL_NAME": "test-model",
        "EMBEDDING_MODEL": "test-embed-model",
        "CORPUS_DIR": str(corpus),
        "INDEX_DIR": str(index),
    }


def _assert_no_values_leak(exc: BaseException, env: dict[str, str]) -> None:
    """No variable value (and no host path) may appear in the message or the full traceback.

    Short values (such as "10") are checked against the message only: the traceback holds line
    numbers, so a substring match there would fail for the wrong reason after an unrelated edit.
    """
    message = str(exc) + repr(exc)
    full = message + "".join(traceback.format_exception(exc))
    for value in env.values():
        if not value.strip():
            continue
        assert value not in (message if len(value) <= 4 else full)


def test_defaults_applied_when_only_required_vars_set(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    settings = load_settings(env)

    assert settings.llm_api_key == SECRET
    assert settings.embedding_api_key is None
    assert settings.model_name == "test-model"
    assert settings.embedding_model == "test-embed-model"
    assert settings.corpus_dir == (_work(tmp_path) / "corpus").resolve()
    assert settings.index_dir == (_work(tmp_path) / "index").resolve()
    assert settings.max_iterations == DEFAULT_MAX_ITERATIONS
    assert settings.max_searches == DEFAULT_MAX_SEARCHES
    assert settings.top_k == DEFAULT_TOP_K
    assert settings.chunk_size == DEFAULT_CHUNK_SIZE
    assert settings.chunk_overlap == DEFAULT_CHUNK_OVERLAP
    assert settings.max_chunk_chars == DEFAULT_MAX_CHUNK_CHARS
    assert settings.max_observation_chars == DEFAULT_MAX_OBSERVATION_CHARS
    assert settings.max_ingest_file_bytes == DEFAULT_MAX_INGEST_FILE_BYTES
    assert settings.max_pdf_pages == DEFAULT_MAX_PDF_PAGES
    assert settings.llm_timeout_seconds == DEFAULT_LLM_TIMEOUT_SECONDS
    assert settings.llm_max_retries == DEFAULT_LLM_MAX_RETRIES
    assert settings.embedding_timeout_seconds == DEFAULT_EMBEDDING_TIMEOUT_SECONDS
    assert settings.embedding_max_retries == DEFAULT_EMBEDDING_MAX_RETRIES
    assert settings.max_response_bytes == DEFAULT_MAX_RESPONSE_BYTES


def test_llm_base_url_defaults_when_unset_or_blank(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    assert load_settings(env).llm_base_url == DEFAULT_LLM_BASE_URL
    env["LLM_BASE_URL"] = "   "
    assert load_settings(env).llm_base_url == DEFAULT_LLM_BASE_URL


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://api.example.com/v1", "https://api.example.com/v1"),
        ("  https://api.example.com/v1/  ", "https://api.example.com/v1"),
        ("https://api.example.com", "https://api.example.com"),
        ("https://api.example.com:8443/v1//", "https://api.example.com:8443/v1"),
        ("https://[::1]:8443/v1", "https://[::1]:8443/v1"),  # an IPv6 literal is a valid host
        ("HTTPS://api.example.com/v1", "HTTPS://api.example.com/v1"),  # case-insensitive scheme
    ],
)
def test_llm_base_url_accepts_https_and_strips_trailing_slash(
    tmp_path: Path, raw: str, expected: str
) -> None:
    env = _base_env(tmp_path)
    env["LLM_BASE_URL"] = raw
    assert load_settings(env).llm_base_url == expected


@pytest.mark.parametrize(
    "raw",
    [
        "http://api.example.com/v1",  # cleartext: the key and the prompt would travel unencrypted
        "ftp://api.example.com/v1",
        "api.example.com/v1",
        "not a url",
        "https://",
        "https:///v1",
        "https://user:pw-SECRET@api.example.com/v1",
        "https://user@api.example.com/v1",
        "https://api.example.com/v1?api-version=2024-01-01",
        "https://api.example.com/v1?",
        "https://api.example.com/v1#frag",
        "https://api.example.com:notaport/v1",
        "https://api.example.com:99999/v1",
        "https://api.example.com:/v1",  # an empty port
        "https://@api.example.com/v1",  # empty userinfo is still userinfo
        "https://api.example.com/v1?/",
        "https://api.example.com/v1 x",  # whitespace inside
        "https://api.example.com/v1\nx",  # a control character inside
        "https://good.example.com\\.evil.example.com/v1",  # a backslash: parsers disagree on it
        "https://api.ex\u00e4mple.com/v1",  # non-ASCII host
        "https://[::1]evil.example.com/v1",  # urllib: host "::1", no port
        "https://api.example.com:443@evil.example.com/v1",  # userinfo that looks like a port
        "https://[::1/v1",  # unclosed bracket
    ],
)
def test_llm_base_url_rejects_unsafe_values_without_echoing_them(tmp_path: Path, raw: str) -> None:
    env = _base_env(tmp_path)
    env["LLM_BASE_URL"] = raw
    with pytest.raises(ConfigError, match="LLM_BASE_URL must be an https URL") as exc_info:
        load_settings(env)
    _assert_no_values_leak(exc_info.value, env)
    # `raise ... from None` would still leave the parser's ValueError (which can echo part of the
    # URL) reachable as __context__, so the error is raised outside the except block.
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None


@pytest.mark.parametrize("var_name", ["TOP_K", "LLM_TIMEOUT_SECONDS", "LLM_MAX_RETRIES"])
def test_invalid_numeric_value_is_not_kept_as_exception_context(
    tmp_path: Path, var_name: str
) -> None:
    env = _base_env(tmp_path)
    env[var_name] = "not-a-number-SECRET"
    with pytest.raises(ConfigError) as exc_info:
        load_settings(env)
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None


def test_llm_retry_and_timeout_have_upper_bounds(tmp_path: Path) -> None:
    ok = _base_env(tmp_path) | {"LLM_MAX_RETRIES": "10", "LLM_TIMEOUT_SECONDS": "600"}
    settings = load_settings(ok)
    assert settings.llm_max_retries == MAX_LLM_MAX_RETRIES == 10
    assert settings.llm_timeout_seconds == MAX_LLM_TIMEOUT_SECONDS == 600.0

    for name, bad in [
        ("LLM_MAX_RETRIES", "11"),
        ("LLM_MAX_RETRIES", "100000"),
        ("LLM_TIMEOUT_SECONDS", "600.5"),
        ("LLM_TIMEOUT_SECONDS", "1e10"),
    ]:
        env = _base_env(tmp_path)
        env[name] = bad
        with pytest.raises(ConfigError, match=f"{name} must be at most") as exc_info:
            load_settings(env)
        _assert_no_values_leak(exc_info.value, env)


@pytest.mark.parametrize("var_name", ["LLM_TIMEOUT_SECONDS", "EMBEDDING_TIMEOUT_SECONDS"])
@pytest.mark.parametrize("bad", ["nan", "inf", "-inf", "NaN", "Infinity"])
def test_timeouts_must_be_finite(tmp_path: Path, var_name: str, bad: str) -> None:
    # Without the isfinite check, "nan" passes `value <= 0.0` (False) and "inf" is accepted.
    env = _base_env(tmp_path)
    env[var_name] = bad
    with pytest.raises(ConfigError, match="positive finite number"):
        load_settings(env)


def test_llm_base_url_is_excluded_from_settings_repr(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    env["LLM_BASE_URL"] = "https://internal-host.example.com/v1"
    assert "internal-host" not in repr(load_settings(env))


def test_spec_fixed_default_values_are_pinned() -> None:
    """The spec fixes these seven values; comparing to DEFAULT_* alone would not catch drift."""
    assert DEFAULT_MAX_ITERATIONS == 10
    assert DEFAULT_MAX_OBSERVATION_CHARS == 8_000
    assert DEFAULT_LLM_TIMEOUT_SECONDS == 30.0
    assert DEFAULT_LLM_MAX_RETRIES == 2
    assert DEFAULT_EMBEDDING_TIMEOUT_SECONDS == 30.0
    assert DEFAULT_EMBEDDING_MAX_RETRIES == 2
    assert DEFAULT_MAX_RESPONSE_BYTES == 5 * 1024 * 1024


def test_provisional_defaults_satisfy_cross_field_rules() -> None:
    assert DEFAULT_CHUNK_OVERLAP < DEFAULT_CHUNK_SIZE
    assert DEFAULT_MAX_CHUNK_CHARS <= DEFAULT_MAX_OBSERVATION_CHARS


def test_dotenv_read_failure_raises_config_error_without_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_path = str(tmp_path / "project" / ".env")

    def _boom(*_args: object, **_kwargs: object) -> dict[str, str | None]:
        raise PermissionError(13, "Permission denied", secret_path)

    monkeypatch.setattr(config, "dotenv_values", _boom)
    with pytest.raises(ConfigError, match=r"\.env") as exc_info:
        load_settings(None)
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__ is True
    assert secret_path not in str(exc_info.value)
    assert secret_path not in "".join(traceback.format_exception(exc_info.value))


def test_dotenv_values_are_not_interpolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _base_env(tmp_path)
    (tmp_path / "project" / ".env").write_text(
        f"LLM_API_KEY=sk-${{NOT_A_VAR}}-tail\nMODEL_NAME={env['MODEL_NAME']}\n"
        f"EMBEDDING_MODEL={env['EMBEDDING_MODEL']}\nCORPUS_DIR={env['CORPUS_DIR']}\n"
        f"INDEX_DIR={env['INDEX_DIR']}\n",
        encoding="utf-8",
    )
    for name in ALL_VARS:
        monkeypatch.delenv(name, raising=False)
    assert load_settings(None).llm_api_key == "sk-${NOT_A_VAR}-tail"


def test_settings_is_frozen(tmp_path: Path) -> None:
    settings = load_settings(_base_env(tmp_path))
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.top_k = 99  # type: ignore[misc]


@pytest.mark.parametrize(
    ("var_name", "raw_value", "attr_name", "expected"),
    [
        ("MAX_ITERATIONS", "15", "max_iterations", 15),
        ("MAX_SEARCHES", "8", "max_searches", 8),
        ("TOP_K", "3", "top_k", 3),
        ("CHUNK_SIZE", "1500", "chunk_size", 1500),
        ("CHUNK_OVERLAP", "100", "chunk_overlap", 100),
        ("MAX_CHUNK_CHARS", "3000", "max_chunk_chars", 3000),
        ("MAX_OBSERVATION_CHARS", "12000", "max_observation_chars", 12000),
        ("MAX_INGEST_FILE_BYTES", "2048", "max_ingest_file_bytes", 2048),
        ("MAX_PDF_PAGES", "50", "max_pdf_pages", 50),
        ("LLM_TIMEOUT_SECONDS", "45.5", "llm_timeout_seconds", 45.5),
        ("LLM_MAX_RETRIES", "4", "llm_max_retries", 4),
        ("EMBEDDING_TIMEOUT_SECONDS", "12.5", "embedding_timeout_seconds", 12.5),
        ("EMBEDDING_MAX_RETRIES", "1", "embedding_max_retries", 1),
    ],
)
def test_numeric_overrides(
    tmp_path: Path,
    var_name: str,
    raw_value: str,
    attr_name: str,
    expected: int | float,
) -> None:
    env = _base_env(tmp_path)
    env[var_name] = raw_value
    settings = load_settings(env)
    assert getattr(settings, attr_name) == expected


def test_blank_numeric_override_uses_default(tmp_path: Path) -> None:
    # A blank value means "not set", the same rule as an empty EMBEDDING_API_KEY.
    env = _base_env(tmp_path)
    env["TOP_K"] = "   "
    env["LLM_TIMEOUT_SECONDS"] = ""
    settings = load_settings(env)
    assert settings.top_k == DEFAULT_TOP_K
    assert settings.llm_timeout_seconds == DEFAULT_LLM_TIMEOUT_SECONDS


@pytest.mark.parametrize(
    "var_name",
    ["LLM_API_KEY", "MODEL_NAME", "EMBEDDING_MODEL", "CORPUS_DIR", "INDEX_DIR"],
)
@pytest.mark.parametrize("bad_value", [None, "", "   \t\n  "])
def test_missing_or_blank_required_var_raises(
    tmp_path: Path, var_name: str, bad_value: str | None
) -> None:
    env = _base_env(tmp_path)
    if bad_value is None:
        del env[var_name]
    else:
        env[var_name] = bad_value

    with pytest.raises(ConfigError) as exc_info:
        load_settings(env)
    assert var_name in str(exc_info.value)
    _assert_no_values_leak(exc_info.value, env)


@pytest.mark.parametrize(
    "var_name",
    [
        "MAX_ITERATIONS",
        "MAX_SEARCHES",
        "TOP_K",
        "CHUNK_SIZE",
        "MAX_CHUNK_CHARS",
        "MAX_OBSERVATION_CHARS",
        "MAX_INGEST_FILE_BYTES",
        "MAX_PDF_PAGES",
        "LLM_TIMEOUT_SECONDS",
        "EMBEDDING_TIMEOUT_SECONDS",
    ],
)
@pytest.mark.parametrize("bad_value", ["not-a-number", "0", "-5"])
def test_positive_numeric_rejects_invalid_zero_negative(
    tmp_path: Path, var_name: str, bad_value: str
) -> None:
    env = _base_env(tmp_path)
    env[var_name] = bad_value
    with pytest.raises(ConfigError) as exc_info:
        load_settings(env)
    msg = str(exc_info.value)
    assert var_name in msg
    assert bad_value not in msg


@pytest.mark.parametrize(
    ("var_name", "attr_name"),
    [
        ("CHUNK_OVERLAP", "chunk_overlap"),
        ("LLM_MAX_RETRIES", "llm_max_retries"),
        ("EMBEDDING_MAX_RETRIES", "embedding_max_retries"),
    ],
)
def test_zero_allowed_numeric_accepts_zero_rejects_negative_and_text(
    tmp_path: Path, var_name: str, attr_name: str
) -> None:
    env = _base_env(tmp_path)
    env[var_name] = "0"
    assert getattr(load_settings(env), attr_name) == 0

    for bad_value in ("-1", "not-a-number"):
        env[var_name] = bad_value
        with pytest.raises(ConfigError) as exc_info:
            load_settings(env)
        assert var_name in str(exc_info.value)
        assert bad_value not in str(exc_info.value)


@pytest.mark.parametrize("var_name", ["TOP_K", "LLM_TIMEOUT_SECONDS", "CHUNK_OVERLAP"])
def test_invalid_numeric_value_never_reaches_the_traceback(tmp_path: Path, var_name: str) -> None:
    # A key pasted onto the wrong line must not show up as the "direct cause" of the error.
    env = _base_env(tmp_path)
    env[var_name] = "sk-pasted-SECRET"
    with pytest.raises(ConfigError) as exc_info:
        load_settings(env)
    assert exc_info.value.__cause__ is None
    assert "sk-pasted-SECRET" not in "".join(traceback.format_exception(exc_info.value))


def test_cross_field_chunk_overlap_ge_chunk_size(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    env["CHUNK_SIZE"] = "500"
    env["CHUNK_OVERLAP"] = "500"
    with pytest.raises(ConfigError) as exc_info:
        load_settings(env)
    msg = str(exc_info.value)
    assert "CHUNK_OVERLAP" in msg
    assert "CHUNK_SIZE" in msg


def test_cross_field_max_chunk_chars_gt_max_observation_chars(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    env["MAX_CHUNK_CHARS"] = "9000"
    env["MAX_OBSERVATION_CHARS"] = "8000"
    with pytest.raises(ConfigError) as exc_info:
        load_settings(env)
    msg = str(exc_info.value)
    assert "MAX_CHUNK_CHARS" in msg
    assert "MAX_OBSERVATION_CHARS" in msg


def test_cross_field_boundaries_are_accepted(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    env["CHUNK_SIZE"] = "500"
    env["CHUNK_OVERLAP"] = "499"
    env["MAX_CHUNK_CHARS"] = "8000"
    env["MAX_OBSERVATION_CHARS"] = "8000"
    settings = load_settings(env)
    assert settings.chunk_overlap == 499
    assert settings.max_chunk_chars == settings.max_observation_chars == 8000


def test_relative_paths_resolve_against_project_root_not_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    (project / "data" / "corpus").mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    env = _base_env(tmp_path)
    env["CORPUS_DIR"] = "data/corpus"
    env["INDEX_DIR"] = "data/index/"  # trailing separator, folder does not exist yet
    settings = load_settings(env)

    assert settings.corpus_dir == (project / "data" / "corpus").resolve()
    assert settings.index_dir == (project / "data" / "index").resolve()


def test_absolute_paths_with_trailing_separator_and_mixed_slashes_are_normalised(
    tmp_path: Path,
) -> None:
    env = _base_env(tmp_path)
    corpus = Path(env["CORPUS_DIR"])
    env["CORPUS_DIR"] = str(corpus).replace("\\", "/") + "/"
    env["INDEX_DIR"] = env["INDEX_DIR"] + os.sep
    settings = load_settings(env)
    assert settings.corpus_dir == corpus.resolve()
    assert settings.index_dir == (_work(tmp_path) / "index").resolve()


def test_corpus_dir_missing_or_file_raises(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    env["CORPUS_DIR"] = str(tmp_path / "does_not_exist")
    with pytest.raises(ConfigError, match="CORPUS_DIR") as exc_info:
        load_settings(env)
    _assert_no_values_leak(exc_info.value, env)

    file_path = tmp_path / "a_file.txt"
    file_path.write_text("hi", encoding="utf-8")
    env["CORPUS_DIR"] = str(file_path)
    with pytest.raises(ConfigError, match="CORPUS_DIR") as exc_info:
        load_settings(env)
    _assert_no_values_leak(exc_info.value, env)


def test_corpus_dir_filesystem_root_rejected(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    env["CORPUS_DIR"] = tmp_path.anchor
    with pytest.raises(ConfigError, match="CORPUS_DIR.*filesystem root"):
        load_settings(env)


def test_corpus_dir_home_rejected_even_with_different_case_on_windows(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    env["CORPUS_DIR"] = str(tmp_path / "home")
    with pytest.raises(ConfigError, match="CORPUS_DIR.*home"):
        load_settings(env)

    if os.name == "nt":
        env["CORPUS_DIR"] = str(tmp_path / "home").upper()
        with pytest.raises(ConfigError, match="CORPUS_DIR.*home"):
            load_settings(env)


def test_corpus_dir_symlink_to_filesystem_root_rejected(tmp_path: Path) -> None:
    link = tmp_path / "link_to_root"
    try:
        os.symlink(tmp_path.anchor, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")
    env = _base_env(tmp_path)
    env["CORPUS_DIR"] = str(link)
    with pytest.raises(ConfigError, match="CORPUS_DIR.*filesystem root"):
        load_settings(env)


def test_index_dir_missing_is_accepted(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    assert not Path(env["INDEX_DIR"]).exists()
    assert load_settings(env).index_dir == (_work(tmp_path) / "index").resolve()


def test_index_dir_existing_file_rejected(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    file_path = tmp_path / "idx_file.txt"
    file_path.write_text("x", encoding="utf-8")
    env["INDEX_DIR"] = str(file_path)
    with pytest.raises(ConfigError, match="INDEX_DIR") as exc_info:
        load_settings(env)
    _assert_no_values_leak(exc_info.value, env)


def test_index_dir_filesystem_root_rejected(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    env["INDEX_DIR"] = tmp_path.anchor
    with pytest.raises(ConfigError, match="INDEX_DIR.*filesystem root"):
        load_settings(env)


def test_index_dir_equal_to_home_rejected(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    env["INDEX_DIR"] = str(tmp_path / "home")
    with pytest.raises(ConfigError, match="INDEX_DIR.*home"):
        load_settings(env)

    if os.name == "nt":
        env["INDEX_DIR"] = str(tmp_path / "home").upper()
        with pytest.raises(ConfigError, match="INDEX_DIR.*home"):
            load_settings(env)


def test_index_dir_containing_home_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Ingestion replaces the index on rebuild, so an ancestor of home is as dangerous as home.
    nested_home = tmp_path / "b" / "home"
    nested_home.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: nested_home))
    env = _base_env(tmp_path)
    env["INDEX_DIR"] = str(tmp_path / "b")
    with pytest.raises(ConfigError, match="INDEX_DIR.*home"):
        load_settings(env)


def test_index_dir_equal_to_project_root_rejected(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    env["INDEX_DIR"] = str(tmp_path / "project")
    with pytest.raises(ConfigError, match="INDEX_DIR.*project root"):
        load_settings(env)

    if os.name == "nt":
        env["INDEX_DIR"] = str(tmp_path / "project").upper()
        with pytest.raises(ConfigError, match="INDEX_DIR.*project root"):
            load_settings(env)


def test_index_dir_containing_project_root_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nested_project = tmp_path / "a" / "project"
    nested_project.mkdir(parents=True)
    monkeypatch.setattr(config, "_find_project_root", lambda: nested_project)
    env = _base_env(tmp_path)
    env["INDEX_DIR"] = str(tmp_path / "a")
    with pytest.raises(ConfigError, match="INDEX_DIR.*project root"):
        load_settings(env)


@pytest.mark.parametrize(
    ("relative_index", "label"),
    [
        ("corpus", "equal"),
        ("corpus/sub_index", "inside"),
        (".", "containing"),
    ],
)
def test_index_dir_overlapping_corpus_rejected(
    tmp_path: Path, relative_index: str, label: str
) -> None:
    del label  # only names the parametrized case in the test id
    env = _base_env(tmp_path)
    env["INDEX_DIR"] = str((_work(tmp_path) / relative_index).resolve())
    with pytest.raises(ConfigError, match="INDEX_DIR.*CORPUS_DIR") as exc_info:
        load_settings(env)
    _assert_no_values_leak(exc_info.value, env)


def test_index_dir_overlap_is_case_insensitive_on_windows(tmp_path: Path) -> None:
    if os.name != "nt":
        pytest.skip("Windows paths are case-insensitive")
    env = _base_env(tmp_path)
    env["INDEX_DIR"] = str(Path(env["CORPUS_DIR"]) / "sub").upper()
    with pytest.raises(ConfigError, match="INDEX_DIR.*CORPUS_DIR"):
        load_settings(env)


def test_index_dir_symlink_into_corpus_rejected(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    link = tmp_path / "index_link"
    try:
        os.symlink(env["CORPUS_DIR"], link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")
    env["INDEX_DIR"] = str(link)
    with pytest.raises(ConfigError, match="INDEX_DIR.*CORPUS_DIR"):
        load_settings(env)


@pytest.mark.parametrize("var_name", ["CORPUS_DIR", "INDEX_DIR"])
def test_unresolvable_path_raises_config_error_not_a_raw_exception(
    tmp_path: Path, var_name: str
) -> None:
    env = _base_env(tmp_path)
    env[var_name] = "bad\x00path"
    with pytest.raises(ConfigError, match=var_name) as exc_info:
        load_settings(env)
    assert exc_info.value.__cause__ is None


def test_unknown_home_folder_raises_config_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _no_home(cls: type[Path]) -> Path:
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "home", classmethod(_no_home))
    with pytest.raises(ConfigError, match="home"):
        load_settings(_base_env(tmp_path))


def test_repr_and_errors_never_leak_api_keys(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    env["EMBEDDING_API_KEY"] = "sk-embed-SECRET"
    rendered = repr(load_settings(env))
    assert SECRET not in rendered
    assert "sk-embed-SECRET" not in rendered
    # No variable value at all: also no model names and no absolute corpus/index paths.
    for value in env.values():
        assert value not in rendered
    assert str(tmp_path) not in rendered

    env["CHUNK_SIZE"] = "10"
    env["CHUNK_OVERLAP"] = "10"
    with pytest.raises(ConfigError) as exc_info:
        load_settings(env)
    _assert_no_values_leak(exc_info.value, env)


def test_empty_embedding_api_key_treated_as_none(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    env["EMBEDDING_API_KEY"] = "   "
    settings = load_settings(env)
    assert settings.embedding_api_key is None


def test_embedding_api_key_is_read_when_set(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    env["EMBEDDING_API_KEY"] = " sk-embed-SECRET "
    assert load_settings(env).embedding_api_key == "sk-embed-SECRET"


def test_very_large_numeric_overrides_accepted(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    env["MAX_INGEST_FILE_BYTES"] = str(10**12)
    settings = load_settings(env)
    assert settings.max_ingest_file_bytes == 10**12


# --- env=None: .env file plus the process environment -------------------------------------------


def _clear_process_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ALL_VARS:
        monkeypatch.delenv(name, raising=False)


def _write_dotenv(tmp_path: Path, env: dict[str, str]) -> None:
    # Single quotes keep Windows backslashes literal in python-dotenv.
    lines = [f"{key}='{value}'" for key, value in env.items()]
    (tmp_path / "project" / ".env").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_env_none_reads_dotenv_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_process_env(monkeypatch)
    _write_dotenv(tmp_path, {**_base_env(tmp_path), "TOP_K": "7"})
    settings = load_settings()
    assert settings.llm_api_key == SECRET
    assert settings.top_k == 7


def test_env_none_process_environment_wins_over_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_process_env(monkeypatch)
    _write_dotenv(tmp_path, {**_base_env(tmp_path), "TOP_K": "7"})
    monkeypatch.setenv("TOP_K", "9")
    assert load_settings().top_k == 9


def test_env_none_without_dotenv_uses_process_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_process_env(monkeypatch)
    assert not (tmp_path / "project" / ".env").exists()
    for key, value in _base_env(tmp_path).items():
        monkeypatch.setenv(key, value)
    assert load_settings().model_name == "test-model"


def test_explicit_mapping_never_reads_dotenv_or_process_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_process_env(monkeypatch)
    _write_dotenv(tmp_path, {**_base_env(tmp_path), "TOP_K": "7"})
    monkeypatch.setenv("MAX_SEARCHES", "99")
    settings = load_settings(_base_env(tmp_path))
    assert settings.top_k == DEFAULT_TOP_K
    assert settings.max_searches == DEFAULT_MAX_SEARCHES
