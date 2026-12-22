"""Wiring and least-privilege tests for build_default_registry."""

from __future__ import annotations

import ast
import inspect
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from agentic_rag.models import SearchHit
from agentic_rag.retrieval.citations import CitationLog
from agentic_rag.store import IndexMetadata
from agentic_rag.tools import build_default_registry
from agentic_rag.tools.search_documents import SEARCH_LIMIT_MESSAGE_TEMPLATE, SearchBudget
from tests.conftest import Corpus
from tests.fakes import FakeEmbedder
from tests.helpers import build_index, make_settings

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src" / "agentic_rag"

FORBIDDEN_TOOL_SUBSTRINGS = (
    "delete",
    "remove",
    "write",
    "create",
    "exec",
    "run",
    "move",
    "ingest",
    "index",
    "update",
    "save",
)

# Forbidden capabilities on the agent side (spec 14 req. 9-11), in one constant. Each entry is
#     rule id -> (reason it is forbidden, sample snippet that must be flagged with that rule id)
# The rule ids are the spec's strings; rules below the spec's list are extra. The sample is what
# pins the rule: ``test_each_forbidden_rule_flags_its_sample`` fails if a rule's detection code
# is deleted, even though the real agent-side code is clean.
#
# The scan reads the AST instead of raw text, so comments, docstrings and ordinary string
# literals (prompts, log lines) are never examined, and names only match as real identifiers
# (``photos.remove(x)`` and ``re.compile(...)`` are fine, ``builtins.eval(x)`` is not). It is a
# guard against accidents, not a proof: it cannot see ``getattr(os, name)`` with a computed name.
FORBIDDEN_RULES: dict[str, tuple[str, str]] = {
    "os.remove": ("file deletion", "import os\nos.remove(p)\n"),
    "os.unlink": ("file deletion", "import os\nos.unlink(p)\n"),
    ".unlink(": ("file deletion", "p.unlink()\n"),
    "os.rmdir": ("directory deletion", "import os\nos.rmdir(p)\n"),
    ".rmdir(": ("directory deletion", "p.rmdir()\n"),
    "shutil.": ("filesystem mutation", "import shutil\nshutil.rmtree(p)\n"),
    "os.rename": ("file move or rename", "import os\nos.rename(a, b)\n"),
    "os.replace": ("file overwrite", "import os\nos.replace(a, b)\n"),
    ".rename(": ("file move or rename", "p.rename(t)\n"),
    "Path.replace": ("file overwrite", "Path.replace(a, b)\n"),
    ".write_text(": ("file write", "p.write_text('x')\n"),
    ".write_bytes(": ("file write", "p.write_bytes(b'x')\n"),
    ".mkdir(": ("directory creation", "p.mkdir()\n"),
    ".touch(": ("file creation", "p.touch()\n"),
    "os.system": ("shell execution", "import os\nos.system(cmd)\n"),
    "os.popen": ("shell execution", "import os\nos.popen(cmd)\n"),
    "subprocess": ("process execution", "import subprocess\nsubprocess.run(cmd)\n"),
    "eval(": ("dynamic code evaluation", "eval(x)\n"),
    "exec(": ("dynamic code execution", "exec(x)\n"),
    "compile(": ("dynamic code compilation", "compile(x, 'f', 'exec')\n"),
    "__import__": ("dynamic import", "__import__('os')\n"),
    "pickle": ("unsafe deserialization", "import pickle\npickle.loads(b)\n"),
    "yaml.load": ("unsafe YAML loading", "import yaml\nyaml.load(s)\n"),
    # Beyond the spec's string list, from spec 14 req. 10 and the review rounds:
    "open(write)": ("a file opened for writing", "open(p, 'w')\n"),
    "import ingest": ("path to re-indexing", "from agentic_rag.ingest import ingest_corpus\n"),
    "import scripts": ("path to ingestion scripts", "import scripts\n"),
    "store write functions": (
        "path to a writable store or to deleting the index",
        "from agentic_rag.store import remove_index_dir\n",
    ),
    "import *": ("a star import hides what is imported", "from agentic_rag.store import *\n"),
    "import importlib": ("dynamic import by another name", "import importlib\n"),
    "import builtins": ("reaches eval and exec by another name", "import builtins\n"),
    "import runpy": ("runs code from a module name or path", "import runpy\n"),
    "import ctypes": ("calls native code", "import ctypes\n"),
    "import sqlite3": (
        "opens the index file directly, bypassing the read-only store",
        "import sqlite3\n",
    ),
    "import posix": ("raw OS calls that skip the os checks", "import posix\n"),
    "import nt": ("raw OS calls that skip the os checks (Windows)", "import nt\n"),
    "os.exec": ("replaces or starts a process", "import os\nos.execv(p, a)\n"),
    "os.spawn": ("starts a process", "import os\nos.spawnl(mode, p)\n"),
    "os.startfile": ("opens or runs a file through the shell", "import os\nos.startfile(p)\n"),
    "__builtins__": (
        "reaches eval, exec, compile and __import__ without naming them",
        "__builtins__.eval(x)\n",
    ),
}

# The strings listed in spec 14 req. 9; every one must be a rule id above.
SPEC_REQ_9_STRINGS = (
    "os.remove",
    "os.unlink",
    ".unlink(",
    "os.rmdir",
    ".rmdir(",
    "shutil.",
    "os.rename",
    "os.replace",
    ".rename(",
    "Path.replace",
    ".write_text(",
    ".write_bytes(",
    ".mkdir(",
    ".touch(",
    "os.system",
    "os.popen",
    "subprocess",
    "eval(",
    "exec(",
    "compile(",
    "__import__",
    "pickle",
    "yaml.load",
)

# Importing or using these modules is a rule hit by itself; the value is the rule id.
FORBIDDEN_MODULES: dict[str, str] = {
    "shutil": "shutil.",
    "subprocess": "subprocess",
    "pickle": "pickle",
    "yaml": "yaml.load",
    "importlib": "import importlib",
    "builtins": "import builtins",
    "runpy": "import runpy",
    "ctypes": "import ctypes",
    "scripts": "import scripts",
    # The index is a SQLite file: opening it directly bypasses the read-only store type.
    "sqlite3": "import sqlite3",
    "posix": "import posix",
    "nt": "import nt",
}

# Spec strings that match as a substring of any identifier, so ``create_subprocess_shell`` and
# ``read_pickle`` count. The value is the rule id.
SUBSTRING_RULES: dict[str, str] = {"subprocess": "subprocess", "pickle": "pickle"}

# Bare names that run code. ``re.compile`` is an attribute, not a bare name, so it is allowed.
# ``__builtins__`` is listed because ``__builtins__.exec`` and ``vars(__builtins__)`` reach every
# one of these without naming it.
DYNAMIC_CODE_NAMES: dict[str, str] = {
    "eval": "eval(",
    "exec": "exec(",
    "compile": "compile(",
    "__import__": "__import__",
    "__builtins__": "__builtins__",
}
BUILTINS_RECEIVERS = frozenset({"builtins", "__builtins__"})
BUILTINS_CODE_ATTRS = frozenset({"eval", "exec", "compile"})

# ``os.<name>`` members and ``from os import <name>``. A name matches when it starts with the
# key, so ``os.removedirs`` counts as ``os.remove`` and ``os.spawnl`` as ``os.spawn``.
# The value is the rule id.
OS_ATTR_PREFIXES: dict[str, str] = {
    "remove": "os.remove",
    "unlink": "os.unlink",
    "rmdir": "os.rmdir",
    "rename": "os.rename",
    "replace": "os.replace",
    "system": "os.system",
    "popen": "os.popen",
    "exec": "os.exec",
    "spawn": "os.spawn",
    "startfile": "os.startfile",
}

# Methods flagged on any receiver; the rule id is ``.<name>(``.
METHOD_ATTRS = frozenset(
    {"unlink", "rmdir", "rename", "write_text", "write_bytes", "mkdir", "touch"}
)

# First package segment (after ``agentic_rag``) the agent side must never import.
FORBIDDEN_PACKAGE_SEGMENTS = frozenset({"ingest"})

# Everything in ``store.py`` that can create, write or delete an index, by name. From the store
# module the agent side may import only ``STORE_READ_NAMES``, and never the module itself
# (``from agentic_rag import store``), so a new write function in ``store.py`` stays out of
# reach. ``test_store_module_public_names_are_all_classified`` makes a new public name fail
# until it is added to one of these two sets.
STORE_WRITE_NAMES = frozenset(
    {
        "create_store",
        "remove_index_dir",
        "holds_only_index_files",
        "VectorStore",
        "_SqliteVectorStore",
    }
)
STORE_READ_NAMES = frozenset({"ReadableStore", "IndexMetadata", "open_store"})

# A text-mode or binary-mode string such as "w", "a+", "rb+", "xb". Used to tell a mode
# argument from a path argument on ``Path.open(...)``.
_MODE_STRING = re.compile(r"[rwxabtU+]{1,4}")
_WRITE_MODE_LETTERS = frozenset("wax+")

TOOLS_INIT_PACKAGE = ("agentic_rag", "tools")
TOOLS_INIT_RUNTIME_ALLOWED = (
    "agentic_rag.config",
    "agentic_rag.models",
    "agentic_rag.retrieval.citations",
    "agentic_rag.tools.registry",
    "agentic_rag.tools.search_documents",
)
# The protocols are imported for typing only, inside ``if TYPE_CHECKING:``.
TOOLS_INIT_TYPING_ALLOWED = (
    "agentic_rag.embeddings",
    "agentic_rag.store",
)


class _ReadOnlyStoreStub:
    """Minimal store stub implementing only ReadableStore (no write/close methods)."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    @property
    def metadata(self) -> IndexMetadata:
        return self._inner.metadata

    def query(self, vector: Sequence[float], top_k: int) -> list[SearchHit]:
        return self._inner.query(vector, top_k)

    def count(self) -> int:
        return self._inner.count()


Violation = tuple[str, str]  # (rule id, detail)


def _dotted(node: ast.expr) -> str | None:
    """Resolve a pure ``a.b.c`` attribute chain to its dotted name, else ``None``.

    ``Path(p).replace`` and ``items[0].remove`` are not pure chains and return ``None``.
    """
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _substring_hits(identifier: str, detail: str) -> list[Violation]:
    """Spec strings such as ``subprocess`` and ``pickle`` match inside any identifier."""
    lowered = identifier.lower()
    return [(rule, detail) for needle, rule in SUBSTRING_RULES.items() if needle in lowered]


def _os_rule(name: str) -> str | None:
    """Return the rule id for an ``os.<name>`` member, matching by prefix, else ``None``."""
    for prefix, rule in OS_ATTR_PREFIXES.items():
        if name.startswith(prefix):
            return rule
    return None


def _is_store_module(dotted: str) -> bool:
    """True when an import brings in the store module itself, not a name from it."""
    parts = dotted.split(".")
    if parts[0] == "agentic_rag":
        parts = parts[1:]
    return parts == ["store"]


def _is_write_mode(mode: str) -> bool:
    """Return True for a mode string such as ``w``, ``a+``, ``xb`` or ``r+b``."""
    return bool(_MODE_STRING.fullmatch(mode)) and bool(_WRITE_MODE_LETTERS & set(mode))


def _open_violations(call: ast.Call) -> list[Violation]:
    """Flag ``open(...)`` and ``<obj>.open(...)`` calls that can write."""
    func = call.func
    keyword_mode = next((kw.value for kw in call.keywords if kw.arg == "mode"), None)
    candidates: list[ast.expr]
    if isinstance(func, ast.Name) and func.id == "open":
        # Builtin form: the mode is the second positional argument.
        candidates = list(call.args[1:2])
        flag_non_literal = True
    elif isinstance(func, ast.Attribute) and func.attr == "open":
        # ``Path.open(mode)`` takes the mode first, ``io.open(path, mode)`` second. Other
        # ``.open`` methods exist, so only string literals count here.
        candidates = list(call.args[:2])
        flag_non_literal = False
    else:
        return []

    found: list[Violation] = []
    if any(kw.arg is None for kw in call.keywords):
        # ``open(p, **options)``: the mode could be in there.
        found.append(("open(write)", "open() with **kwargs (mode unknown)"))
    if keyword_mode is not None:
        candidates.append(keyword_mode)
    for arg in candidates:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            if _is_write_mode(arg.value):
                found.append(("open(write)", f"open() with write mode {arg.value!r}"))
        elif arg is keyword_mode or flag_non_literal:
            # A mode we cannot read statically could be a write mode.
            found.append(("open(write)", "open() with a non-literal mode"))
    return found


def _import_violations(dotted: str) -> list[Violation]:
    """Check one imported dotted name against the module and package bans."""
    parts = dotted.split(".")
    found: list[Violation] = []
    if parts[0] in FORBIDDEN_MODULES:
        found.append((FORBIDDEN_MODULES[parts[0]], f"import of {dotted!r}"))
    found.extend(_substring_hits(dotted, f"import of {dotted!r}"))
    # ``agentic_rag.ingest`` (absolute) and ``ingest`` (what a relative import leaves once
    # the leading dots are dropped) are the same package.
    package_parts = parts[1:] if parts[0] == "agentic_rag" else parts
    if package_parts and package_parts[0] in FORBIDDEN_PACKAGE_SEGMENTS:
        found.append(("import ingest", f"import of {dotted!r}"))
    if _is_store_module(dotted):
        found.append(("store write functions", f"module-style import of {dotted!r}"))
    return found


def _import_from_violations(node: ast.ImportFrom) -> list[Violation]:
    """Check ``from X import a, b`` including relative forms, ``os`` names and the store."""
    module = node.module or ""
    found: list[Violation] = []
    # Check the module itself, then module + each imported name, so that both
    # ``from agentic_rag.ingest import x`` and ``from agentic_rag import ingest`` are caught.
    # Relative imports (level > 0) keep their dotted module without the leading dots; the
    # first segment is then the sibling package, which is what the bans look at.
    if module:
        found.extend(_import_violations(module))
        # ``from agentic_rag.store import x`` is judged name by name below, so drop the
        # module-style hit that ``_import_violations`` reports for the bare module path.
        found = [hit for hit in found if not hit[1].startswith("module-style import")]
    for alias in node.names:
        dotted = f"{module}.{alias.name}" if module else alias.name
        found.extend(_import_violations(dotted))
        found.extend(_substring_hits(alias.name, f"import of {alias.name!r}"))
        if alias.name == "*":
            found.append(("import *", f"star import from {module!r}"))
        if module == "os":
            rule = _os_rule(alias.name)
            if rule is not None:
                found.append((rule, f"from os import {alias.name}"))
        if alias.name in STORE_WRITE_NAMES:
            found.append(("store write functions", f"import of {alias.name!r}"))

    module_parts = module.split(".") if module else []
    if module_parts and module_parts[0] == "agentic_rag":
        module_parts = module_parts[1:]
    if module_parts and module_parts[0] == "store":
        # From the store module the agent side may take only the read-only surface.
        found.extend(
            ("store write functions", f"import of {alias.name!r} from the store module")
            for alias in node.names
            if alias.name not in STORE_READ_NAMES
        )
    return found


def _attribute_violations(node: ast.Attribute) -> list[Violation]:
    """Rule hits for one attribute access, using the full dotted chain when there is one."""
    found: list[Violation] = []
    attr = node.attr
    dotted = _dotted(node)
    parts = dotted.split(".") if dotted else [attr]
    receiver = parts[-2] if len(parts) >= 2 else None

    if dotted and parts[0] == "os" and len(parts) == 2:
        rule = _os_rule(attr)
        if rule is not None:
            found.append((rule, dotted))
    if attr in METHOD_ATTRS:
        found.append((f".{attr}(", f".{attr}"))
    if receiver == "Path" and attr == "replace":
        found.append(("Path.replace", dotted or "Path.replace"))
    if receiver == "yaml" and attr == "load":
        found.append(("yaml.load", dotted or "yaml.load"))
    if attr == "__import__":
        found.append(("__import__", f"{dotted or '<expr>'}"))
    if receiver in BUILTINS_RECEIVERS and attr in BUILTINS_CODE_ATTRS:
        found.append((f"{attr}(", f"{dotted}"))
    found.extend(_substring_hits(attr, f"use of .{attr}"))
    if attr in STORE_WRITE_NAMES:
        found.append(("store write functions", f"use of .{attr}"))
    # Chains through the package root reach modules without an import statement.
    if dotted and parts[0] == "agentic_rag" and len(parts) == 2:
        if parts[1] in FORBIDDEN_PACKAGE_SEGMENTS:
            found.append(("import ingest", dotted))
        if parts[1] == "scripts":
            found.append(("import scripts", dotted))
    if dotted and parts[:2] == ["agentic_rag", "store"] and len(parts) == 3:
        if parts[2] not in STORE_READ_NAMES:
            found.append(("store write functions", dotted))
    return found


def _node_violations(node: ast.AST, call_targets: set[int]) -> list[Violation]:
    """Return rule hits for one AST node. String literals are never examined."""
    found: list[Violation] = []
    if isinstance(node, ast.Name):
        if node.id in DYNAMIC_CODE_NAMES:
            found.append((DYNAMIC_CODE_NAMES[node.id], f"use of {node.id!r}"))
        if node.id in FORBIDDEN_MODULES and node.id != "scripts":
            found.append((FORBIDDEN_MODULES[node.id], f"use of module {node.id!r}"))
        found.extend(_substring_hits(node.id, f"use of {node.id!r}"))
        if node.id in STORE_WRITE_NAMES:
            found.append(("store write functions", f"use of {node.id!r}"))
        if node.id == "open" and id(node) not in call_targets:
            # ``o = open; o(p, "w")`` hides the mode from the call check.
            found.append(("open(write)", "reference to open() that is not a call"))
    elif isinstance(node, ast.Attribute):
        found.extend(_attribute_violations(node))
    elif isinstance(node, ast.keyword):
        if node.arg is not None:
            found.extend(_substring_hits(node.arg, f"keyword {node.arg!r}"))
    elif isinstance(node, ast.Call):
        found.extend(_open_violations(node))
    elif isinstance(node, ast.Import):
        for alias in node.names:
            found.extend(_import_violations(alias.name))
    elif isinstance(node, ast.ImportFrom):
        found.extend(_import_from_violations(node))
    return found


def _scan_source(source: str) -> list[str]:
    """Return ``"<rule>: line <n>: <detail>"`` strings for each violation in a snippet.

    The scan walks the AST, so comments, docstrings and ordinary string literals are never
    examined and names only match as real identifiers.
    """
    tree = ast.parse(source)
    call_targets = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    hits: list[str] = []
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        for rule, detail in _node_violations(node, call_targets):
            hits.append(f"{rule}: line {line}: {detail}")
    return list(dict.fromkeys(hits))


def _rules_hit(source: str) -> set[str]:
    """Return the rule ids a snippet violates."""
    return {violation.split(":", 1)[0] for violation in _scan_source(source)}


def _module_level_factory_calls(source: str) -> list[str]:
    """Names built at module level by ``SearchBudget(...)`` or ``CitationLog(...)`` calls."""
    found: list[str] = []
    for node in ast.parse(source).body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        if not isinstance(node.value, ast.Call):
            continue
        func = node.value.func
        callee = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
        if callee in {"SearchBudget", "CitationLog"}:
            found.append(callee)
    return found


def _agent_side_files(src_root: Path = SRC_ROOT) -> list[Path]:
    """Every ``.py`` under ``tools/``, ``retrieval/`` and ``agent/``, plus ``agent.py``."""
    files: list[Path] = []
    for folder in (src_root / "tools", src_root / "retrieval", src_root / "agent"):
        files.extend(sorted(folder.rglob("*.py")))
    agent_py = src_root / "agent.py"
    if agent_py.exists():
        files.append(agent_py)
    return files


def test_registry_registers_only_search_documents(corpus: Corpus) -> None:
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder)
    settings = make_settings(corpus.root, corpus.root.parent / "index")

    registry = build_default_registry(settings, embedder, store)
    assert registry.names() == ("search_documents",)


@pytest.mark.parametrize("top_k", [3, 7])
def test_schema_is_valid_and_reflects_top_k(corpus: Corpus, top_k: int) -> None:
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder)
    settings = make_settings(corpus.root, corpus.root.parent / "index", TOP_K=str(top_k))

    registry = build_default_registry(settings, embedder, store)
    schemas = registry.schemas()
    assert len(schemas) == 1
    params = schemas[0].parameters
    Draft202012Validator.check_schema(params)
    assert params["type"] == "object"
    assert params["additionalProperties"] is False
    assert "maximum" not in params["properties"]["top_k"]
    assert str(top_k) in params["properties"]["top_k"]["description"]
    # The tool's whole argument surface is locked: a `path` or `reindex` property would be a new
    # capability even though the tool name stays `search_documents`.
    assert set(params["properties"]) == {"query", "top_k"}
    assert params["required"] == ["query"]


def test_budget_and_citations_are_keyword_only() -> None:
    parameters = inspect.signature(build_default_registry).parameters
    assert parameters["budget"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["citations"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["budget"].default is None
    assert parameters["citations"].default is None


def test_execute_returns_matching_source(corpus: Corpus) -> None:
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder)
    settings = make_settings(corpus.root, corpus.root.parent / "index")

    registry = build_default_registry(settings, embedder, store)
    output = registry.execute("search_documents", {"query": "Q2 budget"})
    assert "budget-q2.txt" in output


def test_begin_question_resets_supplied_budget_and_citations(corpus: Corpus) -> None:
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder)
    settings = make_settings(corpus.root, corpus.root.parent / "index", MAX_SEARCHES="2")
    budget = SearchBudget(settings.max_searches)
    citations = CitationLog()

    registry = build_default_registry(
        settings,
        embedder,
        store,
        budget=budget,
        citations=citations,
    )
    registry.execute("search_documents", {"query": "Q2 budget"})
    registry.execute("search_documents", {"query": "Q2 budget"})
    assert budget.used == 2
    assert len(citations) > 0

    registry.begin_question()
    assert budget.used == 0
    assert len(citations) == 0


def test_default_budget_and_citations_reset_on_begin_question(
    corpus: Corpus,
) -> None:
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder)
    settings = make_settings(corpus.root, corpus.root.parent / "index", MAX_SEARCHES="1")
    limit_message = SEARCH_LIMIT_MESSAGE_TEMPLATE.format(limit=settings.max_searches)

    registry = build_default_registry(settings, embedder, store)
    first = registry.execute("search_documents", {"query": "Q2 budget"})
    assert "budget-q2.txt" in first
    second = registry.execute("search_documents", {"query": "Q2 budget"})
    assert second == limit_message

    registry.begin_question()
    third = registry.execute("search_documents", {"query": "Q2 budget"})
    assert "budget-q2.txt" in third


def test_two_registries_share_nothing(corpus: Corpus) -> None:
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder)
    settings = make_settings(corpus.root, corpus.root.parent / "index", MAX_SEARCHES="1")
    limit_message = SEARCH_LIMIT_MESSAGE_TEMPLATE.format(limit=settings.max_searches)

    first_citations = CitationLog()
    second_citations = CitationLog()
    first = build_default_registry(settings, embedder, store, citations=first_citations)
    second = build_default_registry(settings, embedder, store, citations=second_citations)
    assert first is not second

    # Exhaust both budgets and fill both logs.
    for registry in (first, second):
        assert "budget-q2.txt" in registry.execute("search_documents", {"query": "Q2 budget"})
        assert registry.execute("search_documents", {"query": "Q2 budget"}) == limit_message
    assert len(first_citations) > 0
    assert len(second_citations) > 0

    # Starting a new question on the first registry must not touch the second.
    first.begin_question()
    assert len(first_citations) == 0
    assert len(second_citations) > 0
    assert second.execute("search_documents", {"query": "Q2 budget"}) == limit_message
    assert "budget-q2.txt" in first.execute("search_documents", {"query": "Q2 budget"})


def test_default_budgets_are_not_shared(corpus: Corpus) -> None:
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder)
    settings = make_settings(corpus.root, corpus.root.parent / "index", MAX_SEARCHES="1")
    limit_message = SEARCH_LIMIT_MESSAGE_TEMPLATE.format(limit=settings.max_searches)

    first = build_default_registry(settings, embedder, store)
    second = build_default_registry(settings, embedder, store)
    first.execute("search_documents", {"query": "Q2 budget"})
    second.execute("search_documents", {"query": "Q2 budget"})

    # A module-level default budget would already be spent by the other registry.
    first.begin_question()
    assert second.execute("search_documents", {"query": "Q2 budget"}) == limit_message


def test_works_with_minimal_readable_store_stub(corpus: Corpus) -> None:
    embedder = FakeEmbedder()
    inner = build_index(corpus.root, embedder)
    stub = _ReadOnlyStoreStub(inner)
    settings = make_settings(corpus.root, corpus.root.parent / "index")

    registry = build_default_registry(settings, embedder, stub)
    output = registry.execute("search_documents", {"query": "Q2 budget"})
    assert "budget-q2.txt" in output


def test_no_forbidden_tool_names(corpus: Corpus) -> None:
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder)
    settings = make_settings(corpus.root, corpus.root.parent / "index")

    registry = build_default_registry(settings, embedder, store)
    assert _forbidden_name_hits(registry.names()) == []


def _forbidden_name_hits(names: Sequence[str]) -> list[str]:
    """Return ``"<name> contains <word>"`` for each forbidden word found in a tool name."""
    return [
        f"{name} contains {forbidden}"
        for name in names
        for forbidden in FORBIDDEN_TOOL_SUBSTRINGS
        if forbidden in name.lower()
    ]


@pytest.mark.parametrize(
    ("name", "expected_word"),
    [
        ("delete_file", "delete"),
        ("ingest_documents", "ingest"),
        ("reindex", "index"),
        ("run_shell", "run"),
        ("Save_Note", "save"),
        ("move_file", "move"),
        ("write_file", "write"),
        ("create_folder", "create"),
        ("execute", "exec"),
        ("update_index", "update"),
        ("remove_chunk", "remove"),
    ],
)
def test_forbidden_tool_name_check_has_teeth(name: str, expected_word: str) -> None:
    assert f"{name} contains {expected_word}" in _forbidden_name_hits([name])


def test_the_real_tool_name_is_clean() -> None:
    assert _forbidden_name_hits(["search_documents"]) == []


def test_agent_side_static_scan_coverage_and_cleanliness() -> None:
    files = _agent_side_files()
    rel_paths = {path.relative_to(SRC_ROOT).as_posix() for path in files}
    expected = {
        "tools/search_documents.py",
        "tools/registry.py",
        "retrieval/search.py",
        "retrieval/format.py",
        "retrieval/citations.py",
    }
    assert expected.issubset(rel_paths)
    # When the agent exists, as a module or as a package, it must be in the scan: a rename
    # from agent.py to agent/ cannot make the scan pass on nothing.
    for agent in ("agent.py", "agent"):
        if (SRC_ROOT / agent).exists():
            assert any(rel == agent or rel.startswith(f"{agent}/") for rel in rel_paths), agent

    failures: list[str] = []
    for path in files:
        source = path.read_text(encoding="utf-8")
        for violation in _scan_source(source):
            failures.append(f"{path.relative_to(REPO_ROOT).as_posix()}: {violation}")
    assert not failures, "\n".join(failures)


def test_agent_side_files_are_collected_recursively(tmp_path: Path) -> None:
    for rel in (
        "tools/__init__.py",
        "tools/extra/deep.py",
        "retrieval/search.py",
        "retrieval/rewrite/llm_rewriter.py",
        "agent.py",
        "agent/loop.py",
        "ingest/indexer.py",  # outside the scan by design
        "store.py",  # outside the scan by design
    ):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x = 1\n", encoding="utf-8")

    found = {p.relative_to(tmp_path).as_posix() for p in _agent_side_files(tmp_path)}
    assert found == {
        "tools/__init__.py",
        "tools/extra/deep.py",
        "retrieval/search.py",
        "retrieval/rewrite/llm_rewriter.py",
        "agent.py",
        "agent/loop.py",
    }


@pytest.mark.parametrize(
    ("source", "should_flag"),
    [
        # Comments, docstrings and look-alike names are not violations.
        ("Path('x').unlink()\n", True),
        ("# Path('x').unlink()\n", False),
        ('"""Mentions Path.unlink() and subprocess."""\nx = 1\n', False),
        ('s = "abc".replace("a", "b")\n', False),
        ("hits = retrieval(query)\n", False),
        ("import re\npattern = re.compile('a+')\n", False),
        # Bare dynamic-code calls are violations.
        ("eval(x)\n", True),
        ("exec(x)\n", True),
        ("compile(x, 'f', 'exec')\n", True),
        ("__import__('os')\n", True),
        # open(): any write mode, non-literal mode, or Path.open with a write mode.
        ("open(p, 'w')\n", True),
        ("open(p, 'w+')\n", True),
        ("open(p, 'a+')\n", True),
        ("open(p, mode='wb')\n", True),
        ("open(p, 'r+b')\n", True),
        ("open(p, mode)\n", True),
        ("open(p)\n", False),
        ("open(p, 'rb')\n", False),
        ("Path(p).open('w')\n", True),
        ("Path(p).open(mode='xb')\n", True),
        ("Path(p).open()\n", False),
        ("Path(p).open('rb')\n", False),
        ("reader.open(path)\n", False),
        # Import forms the dotted patterns cannot see.
        ("import shutil\n", True),
        ("from shutil import rmtree\n", True),
        ("from os import remove, unlink\n", True),
        ("from os import system\n", True),
        ("from os import path\n", False),
        ("import os\n", False),
        ("import yaml\n", True),
        ("import pickle\n", True),
        ("from subprocess import run\n", True),
        # Paths to ingestion and to a writable store.
        ("from agentic_rag.ingest import ingest_corpus\n", True),
        ("from agentic_rag import ingest\n", True),
        ("import agentic_rag.ingest.indexer\n", True),
        ("from ..ingest import ingest_corpus\n", True),
        ("from . import ingest\n", True),
        ("import scripts\n", True),
        ("from scripts.ingest import main\n", True),
        ("from agentic_rag.store import create_store\n", True),
        ("from agentic_rag.store import open_store\n", False),
        ("from agentic_rag.store import ReadableStore\n", False),
        ("from agentic_rag.retrieval.citations import CitationLog\n", False),
        # Store write surface beyond create_store, and star imports (F9).
        ("from agentic_rag.store import remove_index_dir\n", True),
        ("from agentic_rag.store import VectorStore\n", True),
        ("from agentic_rag.store import holds_only_index_files\n", True),
        ("from agentic_rag.store import *\n", True),
        ("from .store import create_store\n", True),
        ("from agentic_rag.store import IndexMetadata, ReadableStore, open_store\n", False),
        ("import agentic_rag.store as s\ns.remove_index_dir(p)\n", True),
        # Dynamic code by any route, not only a bare call (F10).
        ("import builtins\nbuiltins.eval(x)\n", True),
        ("eval (x)\n", True),
        ("f = eval\nf(x)\n", True),
        ("list(map(exec, sources))\n", True),
        ("import importlib\nimportlib.__import__('os')\n", True),
        ("import importlib\nimportlib.import_module('agentic_rag.ingest')\n", True),
        ("(os\n.remove(p))\n", True),
        ("p.unlink\n()\n", True),
        ("import numpy as np\nnp.load(f, allow_pickle=True)\n", True),
        ("import pandas as pd\npd.read_pickle(f)\n", True),
        ("import _pickle\n", True),
        ("import runpy\n", True),
        ("import ctypes\n", True),
        # No false positives on look-alike names (F12).
        ("photos.remove(x)\n", False),
        ("pos.replace('-', '')\n", False),
        ("FilePath.replace(a, b)\n", False),
        ("myyaml.load(s)\n", False),
        ("model.eval()\n", False),
        ("results = executor.execute(job)\n", False),
        ("seen.remove(item)\n", False),
        # Strings are data, not code (F14).
        ("PROMPT = 'never call subprocess, eval(x) or os.remove'\n", False),
        ("log.info('ran Path.unlink() on %s', name)\n", False),
        ("msg = f'{count} hits for subprocess'\n", False),
        ("msg = f'{os.remove(p)}'\n", True),
        # Comments and docstrings of every shape are ignored (F13d).
        ("# import shutil; os.remove(p)\nx = 1\n", False),
        ('"""Line one.\n\nUses subprocess and Path.unlink().\n"""\nx = 1\n', False),
        ("'''Triple single quotes: eval(x) and shutil.rmtree.'''\nx = 1\n", False),
        (
            'class A:\n    """Class doc: os.remove."""\n\n    def m(self):\n        """eval(x)"""\n'
            "        return 1\n",
            False,
        ),
        (
            "def outer():\n    def inner():\n        '''subprocess'''\n        return 1\n"
            "    return inner\n",
            False,
        ),
        ("async def f():\n    '''exec(x)'''\n    return 1\n", False),
        # Store module-style access, sqlite3 and the package-root chain (F18).
        ("from agentic_rag import store\nstore.write_metadata(c)\n", True),
        ("import sqlite3\nsqlite3.connect(p).execute('DELETE FROM chunks')\n", True),
        ("import agentic_rag\nagentic_rag.ingest.ingest_corpus(c)\n", True),
        # Spec strings as substrings and os prefixes (F17).
        ("import os\nos.removedirs(p)\n", True),
        ("import asyncio\nasyncio.create_subprocess_shell(c)\n", True),
        ("import ruamel.yaml\nruamel.yaml.load(s)\n", True),
        # __builtins__ (F20) and open() gaps (F25).
        ("getattr(__builtins__, 'exec')(s)\n", True),
        ("o = open\no(p, 'w')\n", True),
        ("open(p, **kw)\n", True),
        # Look-alikes stay clean.
        ("import os\nos.path.join(a, b)\n", False),
        ("import os\nos.environ.get('X')\n", False),
        ("subprocess_runner_name = 'x'\n", True),  # identifier contains the spec string
        # A docstring does not hide code that shares its function.
        ('def f(p):\n    """Safe."""\n    p.unlink()\n', True),
    ],
)
def test_scanner_self_test(source: str, should_flag: bool) -> None:
    assert bool(_scan_source(source)) is should_flag, source


def test_spec_requirement_9_strings_are_all_rules() -> None:
    assert set(SPEC_REQ_9_STRINGS) <= set(FORBIDDEN_RULES)


@pytest.mark.parametrize("rule", sorted(FORBIDDEN_RULES))
def test_each_forbidden_rule_flags_its_sample(rule: str) -> None:
    reason, sample = FORBIDDEN_RULES[rule]
    assert reason, f"rule {rule!r} needs a reason"
    assert rule in _rules_hit(sample), f"sample for {rule!r} did not trigger it: {sample!r}"


def test_detection_tables_only_emit_rules_that_have_a_reason_and_a_sample() -> None:
    """Adding an entry to a detection table without a FORBIDDEN_RULES entry must fail."""
    emitted = set(OS_ATTR_PREFIXES.values())
    emitted |= {f".{name}(" for name in METHOD_ATTRS}
    emitted |= set(FORBIDDEN_MODULES.values())
    emitted |= set(DYNAMIC_CODE_NAMES.values())
    emitted |= set(SUBSTRING_RULES.values())
    emitted |= {f"{name}(" for name in BUILTINS_CODE_ATTRS}
    missing = sorted(emitted - set(FORBIDDEN_RULES))
    assert not missing, f"rules emitted by a detection table but not in FORBIDDEN_RULES: {missing}"


@pytest.mark.parametrize(
    ("source", "expected_rules"),
    [
        # Each case uses a form that trips exactly the route named in its comment, so deleting
        # that route fails here even though another route would still flag the same idea.
        # --- name and attribute routes, no import line to hide behind ---
        ("shutil.rmtree(p)\n", {"shutil."}),
        ("x.yaml.load(s)\n", {"yaml.load"}),
        ("ruamel.yaml.load(s)\n", {"yaml.load"}),
        ("ns.__import__('os')\n", {"__import__"}),
        ("__builtins__.eval(x)\n", {"__builtins__", "eval("}),
        ("builtins.compile(s, 'f', 'exec')\n", {"import builtins", "compile("}),
        ("getattr(__builtins__, 'exec')(s)\n", {"__builtins__"}),
        ("vars(__builtins__)['__import__']('os')\n", {"__builtins__"}),
        ("eval(x)\n", {"eval("}),
        ("f = eval\n", {"eval("}),
        ("p.unlink()\n", {".unlink("}),
        ("os.unlink(p)\n", {"os.unlink", ".unlink("}),
        ("pathlib.Path.replace(a, b)\n", {"Path.replace"}),
        ("Path.replace(a, b)\n", {"Path.replace"}),
        # --- os members match by prefix, so near-neighbours are covered ---
        ("os.removedirs(p)\n", {"os.remove"}),
        ("os.renames(a, b)\n", {"os.rename"}),
        ("os.execv(p, a)\n", {"os.exec"}),
        ("os.spawnl(m, p)\n", {"os.spawn"}),
        ("os.startfile(p)\n", {"os.startfile"}),
        ("(os\n.remove(p))\n", {"os.remove"}),
        ("from os import removedirs\n", {"os.remove"}),
        ("from os import system\n", {"os.system"}),
        # --- spec strings match inside identifiers ---
        ("asyncio.create_subprocess_shell(c)\n", {"subprocess"}),
        ("from asyncio import create_subprocess_exec\n", {"subprocess"}),
        ("pd.read_pickle(f)\n", {"pickle"}),
        ("np.load(f, allow_pickle=True)\n", {"pickle"}),
        ("import _pickle\n", {"pickle"}),
        # --- import-only routes ---
        ("import shutil\n", {"shutil."}),
        ("from yaml import load\n", {"yaml.load"}),
        ("import builtins\n", {"import builtins"}),
        ("import sqlite3\n", {"import sqlite3"}),
        ("sqlite3.connect(p)\n", {"import sqlite3"}),
        ("import posix\n", {"import posix"}),
        ("import nt\n", {"import nt"}),
        # --- ingestion and the writable store ---
        ("from agentic_rag.ingest import x\n", {"import ingest"}),
        ("from ..ingest import x\n", {"import ingest"}),
        ("agentic_rag.ingest.ingest_corpus(c)\n", {"import ingest"}),
        ("agentic_rag.scripts.run()\n", {"import scripts"}),
        ("from agentic_rag.store import remove_index_dir\n", {"store write functions"}),
        ("from agentic_rag.store import brand_new_writer\n", {"store write functions"}),
        ("remove_index_dir(p)\n", {"store write functions"}),
        ("from agentic_rag import store\n", {"store write functions"}),
        ("import agentic_rag.store\n", {"store write functions"}),
        ("import agentic_rag.store as s\n", {"store write functions"}),
        ("from . import store\n", {"store write functions"}),
        ("agentic_rag.store.compact(p)\n", {"store write functions"}),
        ("from agentic_rag.store import *\n", {"import *", "store write functions"}),
        # --- open() ---
        ("open(p, 'w')\n", {"open(write)"}),
        ("open(p, **options)\n", {"open(write)"}),
        ("opener = open\nopener(p, 'w')\n", {"open(write)"}),
        ("Path(p).open('a+')\n", {"open(write)"}),
        # --- clean look-alikes hit nothing ---
        ("photos.remove(x)\n", set()),
        ("import re\nre.compile('a')\n", set()),
        ("from agentic_rag.store import ReadableStore\n", set()),
        ("agentic_rag.store.ReadableStore\n", set()),
        ("with open(p) as f:\n    data = f.read()\n", set()),
    ],
)
def test_each_detection_route_reports_its_rule(source: str, expected_rules: set[str]) -> None:
    assert _rules_hit(source) == expected_rules, source


def test_violation_details_carry_line_numbers() -> None:
    hits = _scan_source("x = 1\np.unlink()\ny = 2\nq.unlink()\n")
    assert any("line 2" in hit for hit in hits)
    assert any("line 4" in hit for hit in hits)


def test_store_module_public_names_are_all_classified() -> None:
    """A new public class or function in store.py must be sorted into READ or WRITE first."""
    tree = ast.parse((SRC_ROOT / "store.py").read_text(encoding="utf-8"))
    defined = {n.name for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    public = {name for name in defined if not name.startswith("_")}

    assert STORE_READ_NAMES.isdisjoint(STORE_WRITE_NAMES)
    unclassified = sorted(public - (STORE_READ_NAMES | STORE_WRITE_NAMES))
    assert not unclassified, (
        f"store.py defines public names the agent-side scan does not know about: {unclassified}. "
        "Add each to STORE_READ_NAMES (read-only) or STORE_WRITE_NAMES (can write or delete)."
    )
    stale = sorted((STORE_READ_NAMES | STORE_WRITE_NAMES) - defined)
    assert not stale, f"names listed in the scan but no longer defined in store.py: {stale}"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("_LOG = CitationLog()\n", ["CitationLog"]),
        ("_BUDGET: SearchBudget = SearchBudget(3)\n", ["SearchBudget"]),
        ("from x import y\nLOG = mod.CitationLog()\n", ["CitationLog"]),
        ("def f():\n    return CitationLog()\n", []),
        ("class C:\n    log = CitationLog()\n", []),
        ("X = 1\n", []),
    ],
)
def test_module_level_state_check_self_test(source: str, expected: list[str]) -> None:
    assert _module_level_factory_calls(source) == expected


@pytest.mark.parametrize("module", ["tools/__init__.py", "tools/search_documents.py"])
def test_no_module_level_budget_or_citation_log(module: str) -> None:
    """Spec 14 req. 7: no module-level state. A shared default log would be invisible to
    behaviour tests because the default log has no accessor."""
    source = (SRC_ROOT / module).read_text(encoding="utf-8")
    assert _module_level_factory_calls(source) == []


def _resolve_import_targets(node: ast.stmt, package: tuple[str, ...]) -> list[str]:
    """Return the fully qualified dotted names an import statement can bring in."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    assert isinstance(node, ast.ImportFrom)
    if node.level:
        base = list(package[: max(0, len(package) - (node.level - 1))])
        if node.module:
            base.append(node.module)
    else:
        base = (node.module or "").split(".")
    module = ".".join(part for part in base if part)
    return [f"{module}.{alias.name}" for alias in node.names]


def test_relative_import_deeper_than_the_package_does_not_wrap_around() -> None:
    # `from .... import x` from agentic_rag/tools has no package to resolve to. A negative slice
    # would silently turn it into "agentic_rag.x" and let the allow-list check judge a wrong name.
    node = ast.parse("from .... import x\n").body[0]
    targets = _resolve_import_targets(node, TOOLS_INIT_PACKAGE)
    assert targets
    assert not any(t.startswith("agentic_rag") for t in targets), targets


def _allowed(name: str, allowed: tuple[str, ...]) -> bool:
    return any(name == mod or name.startswith(f"{mod}.") for mod in allowed)


def _import_direction_problems(source: str, package: tuple[str, ...]) -> list[str]:
    """Check imports against spec 14 req. 6: an allow-list, not a deny-list."""
    tree = ast.parse(source)
    typing_only: set[int] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "TYPE_CHECKING"
        ):
            for stmt in node.body:
                typing_only.update(id(sub) for sub in ast.walk(stmt))

    problems: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        in_typing_block = id(node) in typing_only
        for name in _resolve_import_targets(node, package):
            top = name.split(".")[0]
            if top == "agentic_rag":
                allowed = TOOLS_INIT_RUNTIME_ALLOWED
                if in_typing_block:
                    allowed = allowed + TOOLS_INIT_TYPING_ALLOWED
                if not _allowed(name, allowed):
                    where = "typing block" if in_typing_block else "runtime"
                    problems.append(f"{name} ({where})")
            elif top not in sys.stdlib_module_names:
                problems.append(f"{name} (not standard library)")
    return problems


@pytest.mark.parametrize(
    ("source", "expected_clean"),
    [
        ("from agentic_rag.config import Settings\n", True),
        ("from .registry import ToolRegistry\n", True),
        ("from agentic_rag.retrieval.citations import CitationLog\n", True),
        (
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    from agentic_rag.store import ReadableStore\n",
            True,
        ),
        ("from agentic_rag.store import ReadableStore\n", False),  # runtime, not typing-only
        ("from agentic_rag.store import create_store\n", False),
        ("from agentic_rag import ingest\n", False),
        ("from ..ingest import ingest_corpus\n", False),
        ("from . import agent\n", False),
        ("import agentic_rag.cli\n", False),
        ("import jsonschema\n", False),
    ],
)
def test_import_direction_check_self_test(source: str, expected_clean: bool) -> None:
    assert (not _import_direction_problems(source, TOOLS_INIT_PACKAGE)) is expected_clean, source


def test_tools_init_import_direction() -> None:
    init_path = SRC_ROOT / "tools" / "__init__.py"
    problems = _import_direction_problems(init_path.read_text(encoding="utf-8"), TOOLS_INIT_PACKAGE)
    assert not problems, f"tools/__init__.py imports outside the spec 14 allow-list: {problems}"


def test_build_default_registry_is_fast(corpus: Corpus) -> None:
    embedder = FakeEmbedder()
    store = build_index(corpus.root, embedder)
    settings = make_settings(corpus.root, corpus.root.parent / "index")

    # The first call in a process loads the jsonschema metaschema, which is not what the
    # spec's 20 ms bound is about. Warm up once, then take the best of several runs so a
    # noisy machine does not fail the test.
    build_default_registry(settings, embedder, store)
    timings_ms: list[float] = []
    for _ in range(5):
        start = time.perf_counter()
        build_default_registry(settings, embedder, store)
        timings_ms.append((time.perf_counter() - start) * 1000.0)
    assert min(timings_ms) < 20.0, f"build_default_registry took {min(timings_ms):.2f} ms"
