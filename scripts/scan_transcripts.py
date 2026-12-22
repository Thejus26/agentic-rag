"""Read-only scanner for secrets, local paths, and emails in live-run transcripts."""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGET = PROJECT_ROOT / "docs" / "transcripts"

_BEARER_RE = re.compile(r"Bearer\s+", re.IGNORECASE)
# Avoid matching normal words such as "risk-free" or "task-list", but still match a key that
# follows a literal "\\n" escape.
_KEY_START = r"(?:(?<![A-Za-z0-9])|(?<=\\[nrt]))"
_SK_KEY_RE = re.compile(_KEY_START + r"sk-")
_GSK_KEY_RE = re.compile(_KEY_START + r"gsk_[A-Za-z0-9]{8,}")
# Any Windows user profile, in plain, escaped, URL-encoded or 8.3 form.
_PROFILE_RE = re.compile(r"[A-Za-z](?::|%3A)(?:\\|/|%5C|%2F)+Users(?:\\|/|%5C|%2F)+", re.IGNORECASE)
EXIT_ERROR = 2
_BOMS = (
    (b"\xff\xfe\x00\x00", "utf-32"),
    (b"\x00\x00\xfe\xff", "utf-32"),
    (b"\xff\xfe", "utf-16"),
    (b"\xfe\xff", "utf-16"),
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


@dataclass(frozen=True)
class Finding:
    """Single pattern match location without echoing matched text."""

    path: Path
    line: int
    pattern: str


def _path_variants(path: Path) -> list[str]:
    """Return resolved and raw string forms of a path with both slash styles."""
    raw = str(path)
    resolved = str(path.resolve())
    variants: set[str] = set()
    for text in (raw, resolved):
        if not text:
            continue
        variants.add(text)
        variants.add(text.replace("\\", "/"))
        variants.add(text.replace("/", "\\"))
        variants.add(text.replace("/", "\\").replace("\\", "\\\\"))
        posix = text.replace("\\", "/")
        variants.add(quote(posix, safe="/:"))
        variants.add(quote(posix, safe="/"))
        variants.add(quote(text, safe=""))
    return sorted(variants, key=len, reverse=True)


def _build_checks(
    *,
    llm_api_keys: Sequence[str] = (),
    embedding_api_keys: Sequence[str] = (),
    corpus_dirs: Sequence[Path] = (),
    index_dirs: Sequence[Path] = (),
    home_dir: Path | None = None,
    username: str | None = None,
) -> list[tuple[str, re.Pattern[str]]]:
    checks: list[tuple[str, re.Pattern[str]]] = []

    for key in llm_api_keys:
        checks.append(("llm-api-key", re.compile(re.escape(key))))
    for key in embedding_api_keys:
        checks.append(("embedding-api-key", re.compile(re.escape(key))))

    checks.append(("bearer-token", _BEARER_RE))
    checks.append(("sk-prefix", _SK_KEY_RE))
    checks.append(("gsk-key", _GSK_KEY_RE))
    checks.append(("user-profile-path", _PROFILE_RE))

    if home_dir is not None:
        for variant in _path_variants(home_dir):
            if len(variant) >= 4:
                checks.append(("home-path", re.compile(re.escape(variant), re.IGNORECASE)))

    if username and len(username) >= 3:
        user_pattern = rf"(?<![A-Za-z0-9_]){re.escape(username)}(?![A-Za-z0-9_])"
        checks.append(("username", re.compile(user_pattern, re.IGNORECASE)))

    for corpus_dir in corpus_dirs:
        for variant in _path_variants(corpus_dir):
            if len(variant) >= 4:
                checks.append(("corpus-path", re.compile(re.escape(variant), re.IGNORECASE)))

    for index_dir in index_dirs:
        for variant in _path_variants(index_dir):
            if len(variant) >= 4:
                checks.append(("index-path", re.compile(re.escape(variant), re.IGNORECASE)))

    checks.append(("email", _EMAIL_RE))
    return checks


def _decode(data: bytes) -> tuple[str, bool]:
    """Return (text, readable). UTF-16/32 is detected by BOM (PowerShell 5.1 writes UTF-16)."""
    encoding = next((name for bom, name in _BOMS if data.startswith(bom)), "utf-8-sig")
    try:
        text = data.decode(encoding)
    except UnicodeDecodeError:
        return data.decode("utf-8", errors="replace"), False
    return text, "\x00" not in text


def scan_file(
    path: Path,
    checks: Sequence[tuple[str, re.Pattern[str]]],
) -> list[Finding]:
    """Scan a single text file; a file that cannot be read as text is itself a finding."""
    findings: list[Finding] = []
    try:
        text, readable = _decode(path.read_bytes())
    except OSError:
        return [Finding(path=path, line=1, pattern="unreadable")]
    if not readable:
        findings.append(Finding(path=path, line=1, pattern="undecodable"))
    for line_no, line in enumerate(text.splitlines(), start=1):
        seen_patterns: set[str] = set()
        for name, pattern in checks:
            if name in seen_patterns:
                continue
            if pattern.search(line):
                seen_patterns.add(name)
                findings.append(Finding(path=path, line=line_no, pattern=name))
    return findings


def _collect_targets(paths: Sequence[Path]) -> list[Path]:
    files: list[Path] = []
    for target in paths:
        if target.is_file():
            files.append(target)
        elif target.is_dir():
            files.extend(child for child in sorted(target.rglob("*")) if child.is_file())
    return files


def _env_values(name: str) -> list[str]:
    """Return every value of name in .env and the process environment.

    Settings are not used: if they failed to load, the key checks would silently disappear.
    """
    dotenv = dotenv_values(PROJECT_ROOT / ".env", interpolate=False)
    found = (dotenv.get(name), os.environ.get(name))
    return list(dict.fromkeys(v.strip() for v in found if v and v.strip()))


def _configured_dirs(name: str, default: Path) -> list[Path]:
    return [default, *(PROJECT_ROOT / value for value in _env_values(name))]


def scan_paths(
    paths: Sequence[Path],
    *,
    llm_api_keys: Sequence[str] = (),
    embedding_api_keys: Sequence[str] = (),
    corpus_dirs: Sequence[Path] = (),
    index_dirs: Sequence[Path] = (),
    home_dir: Path | None = None,
    username: str | None = None,
) -> list[Finding]:
    """Scan files or directories with the configured secret/path/PII checks."""
    checks = _build_checks(
        llm_api_keys=llm_api_keys,
        embedding_api_keys=embedding_api_keys,
        corpus_dirs=corpus_dirs,
        index_dirs=index_dirs,
        home_dir=home_dir,
        username=username,
    )
    findings: list[Finding] = []
    for file_path in _collect_targets(paths):
        findings.extend(scan_file(file_path, checks))
    return findings


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scan transcripts and log files for secrets, local paths, and emails."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Extra files or folders to scan in addition to docs/transcripts/.",
    )
    return parser.parse_args(argv)


def _fail(message: str) -> int:
    print(f"Error: {message}", file=sys.stderr)
    return EXIT_ERROR


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Prints 'file:line pattern-name'; exits 0 clean, 1 on hit, 2 if unable."""
    args = _parse_args(argv)
    try:
        llm_keys = _env_values("LLM_API_KEY")
        embedding_keys = _env_values("EMBEDDING_API_KEY")
        corpus_dirs = _configured_dirs("CORPUS_DIR", PROJECT_ROOT / "data" / "corpus")
        index_dirs = _configured_dirs("INDEX_DIR", PROJECT_ROOT / "data" / "index")
    except (OSError, UnicodeDecodeError):
        return _fail(".env could not be read")
    if not llm_keys:
        return _fail("LLM_API_KEY is not set, so the key check cannot run")

    targets: list[Path] = [DEFAULT_TARGET, *args.paths]
    missing = [target.name for target in targets if not target.exists()]
    if missing:
        return _fail(f"scan target not found: {', '.join(missing)}")
    if not _collect_targets(targets):
        return _fail("no files to scan")

    findings = scan_paths(
        targets,
        llm_api_keys=llm_keys,
        embedding_api_keys=embedding_keys,
        corpus_dirs=corpus_dirs,
        index_dirs=index_dirs,
        home_dir=Path.home(),
        username=os.environ.get("USERNAME") or os.environ.get("USER"),
    )

    for finding in findings:
        try:
            display = finding.path.resolve().relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            display = finding.path.name
        print(f"{display}:{finding.line} {finding.pattern}")

    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
