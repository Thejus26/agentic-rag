"""Offline tests for scripts/scan_transcripts.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "scan_transcripts.py"


def _load_scanner() -> ModuleType:
    spec = importlib.util.spec_from_file_location("scan_transcripts", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["scan_transcripts"] = module
    spec.loader.exec_module(module)
    return module


def test_clean_file_passes_and_is_not_modified(tmp_path: Path) -> None:
    scanner = _load_scanner()
    target = tmp_path / "clean.md"
    content = "# SC-01\n\nResult: pass. No secrets here; this is risk-free text.\n"
    target.write_text(content, encoding="utf-8")

    findings = scanner.scan_paths(
        [target],
        llm_api_keys=["fake-llm-secret-value-123"],
        embedding_api_keys=["fake-embed-secret-456"],
        corpus_dirs=[tmp_path / "corpus"],
        index_dirs=[tmp_path / "index"],
        home_dir=Path(r"C:\Users\alice"),
        username="alice",
    )

    assert findings == []
    assert target.read_text(encoding="utf-8") == content


@pytest.mark.parametrize(
    ("text", "expected_pattern"),
    [
        ("key=fake-llm-secret-value-123\n", "llm-api-key"),
        ("embed=fake-embed-secret-456\n", "embedding-api-key"),
        ("Authorization: Bearer abcdef\n", "bearer-token"),
        ("token sk-abc123def\n", "sk-prefix"),
        ("path C:\\Users\\alice\\docs\n", "home-path"),
        ("path C:/Users/alice/docs\n", "home-path"),
        ("run by alice today\n", "username"),
        ("contact person@example.com for info\n", "email"),
    ],
)
def test_each_pattern_is_detected(
    tmp_path: Path,
    text: str,
    expected_pattern: str,
) -> None:
    scanner = _load_scanner()
    target = tmp_path / "sample.md"
    target.write_text(text, encoding="utf-8")

    findings = scanner.scan_paths(
        [target],
        llm_api_keys=["fake-llm-secret-value-123"],
        embedding_api_keys=["fake-embed-secret-456"],
        corpus_dirs=[tmp_path / "corpus"],
        index_dirs=[tmp_path / "index"],
        home_dir=Path(r"C:\Users\alice"),
        username="alice",
    )

    assert any(f.pattern == expected_pattern for f in findings)
    assert target.read_text(encoding="utf-8") == text


def test_corpus_and_index_paths_detected(tmp_path: Path) -> None:
    scanner = _load_scanner()
    corpus = tmp_path / "my-corpus"
    index = tmp_path / "my-index"
    target = tmp_path / "paths.md"
    target.write_text(f"a: {corpus}\nb: {index.as_posix()}\n", encoding="utf-8")

    findings = scanner.scan_paths(
        [target],
        corpus_dirs=[corpus],
        index_dirs=[index],
    )

    patterns = {(f.line, f.pattern) for f in findings}
    assert (1, "corpus-path") in patterns
    assert (2, "index-path") in patterns


def _isolate(scanner: ModuleType, root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the scanner at a throwaway project root with its own .env and transcripts."""
    transcripts = root / "docs" / "transcripts"
    transcripts.mkdir(parents=True)
    (transcripts / "clean.md").write_text("nothing here\n", encoding="utf-8")
    monkeypatch.setattr(scanner, "PROJECT_ROOT", root)
    monkeypatch.setattr(scanner, "DEFAULT_TARGET", transcripts)
    for name in ("LLM_API_KEY", "EMBEDDING_API_KEY", "CORPUS_DIR", "INDEX_DIR"):
        monkeypatch.delenv(name, raising=False)
    return transcripts


def test_key_from_incomplete_dotenv_is_found_and_not_printed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scanner = _load_scanner()
    transcripts = _isolate(scanner, tmp_path, monkeypatch)
    secret = "super-secret-fake-key-987654"
    # No EMBEDDING_MODEL, CORPUS_DIR or INDEX_DIR: load_settings would refuse this file.
    (tmp_path / ".env").write_text(f"LLM_API_KEY={secret}\n", encoding="utf-8")
    (transcripts / "leak.md").write_text(f"oops {secret}\n", encoding="utf-8")

    code = scanner.main([])
    out = capsys.readouterr().out

    assert code == 1
    assert "leak.md:1 llm-api-key" in out
    assert secret not in out


@pytest.mark.parametrize("case", ["no-key", "missing-target", "no-files"])
def test_exits_2_when_it_cannot_check(
    case: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scanner = _load_scanner()
    transcripts = _isolate(scanner, tmp_path, monkeypatch)
    if case != "no-key":
        monkeypatch.setenv("LLM_API_KEY", "fake-llm-secret-value-123")
    if case == "no-files":
        (transcripts / "clean.md").unlink()
    argv = [str(tmp_path / "typo.log")] if case == "missing-target" else []

    assert scanner.main(argv) == 2


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ("key fake-llm-secret-value-123".encode("utf-16"), "llm-api-key"),
        (b"\x00\x01binary", "undecodable"),
        (b"\xff\xff not utf-8", "undecodable"),
        (b"token gsk_abcdEFGH1234", "gsk-key"),
        (rb"line\nsk-abc123", "sk-prefix"),
        (rb"D:\\Users\\bob\\x", "user-profile-path"),
        (rb"C:\Users\ENERGY~1\x", "user-profile-path"),
        (b"file:///C:/Users/bob%20b/x", "user-profile-path"),
    ],
)
def test_encoded_and_escaped_leaks_are_found(tmp_path: Path, data: bytes, expected: str) -> None:
    scanner = _load_scanner()
    target = tmp_path / "run.log"
    target.write_bytes(data)

    findings = scanner.scan_paths([target], llm_api_keys=["fake-llm-secret-value-123"])

    assert expected in {f.pattern for f in findings}


@pytest.mark.parametrize("form", ["escaped", "url"])
def test_escaped_and_url_encoded_corpus_paths_are_found(tmp_path: Path, form: str) -> None:
    scanner = _load_scanner()
    corpus = tmp_path / "my corpus"
    text = str(corpus).replace("\\", "\\\\") if form == "escaped" else corpus.as_uri()
    target = tmp_path / "run.log"
    target.write_text(text, encoding="utf-8")

    findings = scanner.scan_paths([target], corpus_dirs=[corpus])

    assert "corpus-path" in {f.pattern for f in findings}
