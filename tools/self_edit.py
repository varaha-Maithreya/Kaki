"""
Opt-in self-source inspection, editing, diff, and test tools for Kaki.

Active only when KAKI_ALLOW_SELF_EDIT=1. Strictly scoped to non-secret source files inside
the Kaki repository — secrets (.env, kaki_settings.json, keys), data/, .git/, .venv/, build
artifacts, and core/constitution.py remain refused by both this module and core/constitution.py.
"""

import fnmatch
import os
import py_compile
import re
import subprocess
import sys
from typing import List

from core import constitution
from tools.registry import Tool, ToolError

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SKIP_DIRS = {".git", ".venv", "venv", "data", "__pycache__", "node_modules"}
_MAX_LIST_FILES = 120
_MAX_READ_LINES = 250
_MAX_DIFF_CHARS = 3000
_MAX_TEST_CHARS = 2500
_SHELL_META_RE = re.compile(r"[;&|`$><\r\n]")


def _rel(abs_path: str) -> str:
    return os.path.relpath(abs_path, _ROOT).replace("\\", "/")


def _resolve_source_path(rel_path: str, allow_dir: bool = False) -> str:
    raw = (rel_path or "").strip()
    if not raw:
        if allow_dir:
            return _ROOT
        raise ToolError("path is required.")
    candidate = os.path.expanduser(raw)
    if not os.path.isabs(candidate):
        candidate = os.path.join(_ROOT, candidate)
    resolved = os.path.realpath(candidate)
    reason = constitution.self_edit_path_reason(resolved)
    if reason:
        raise ToolError(f"Refused: {reason}.")
    return resolved


def _list_files(subdir: str = "", pattern: str = "") -> str:
    base = _resolve_source_path(subdir, allow_dir=True)
    if not os.path.isdir(base):
        raise ToolError(f"Directory not found: {subdir or '.'}")
    pat = (pattern or "").strip().lower()
    found: List[str] = []
    truncated = False
    for dirpath, dirnames, filenames in os.walk(base):
        rel_dir = _rel(dirpath).replace("\\", "/")
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in _SKIP_DIRS
            and not (rel_dir == "android/app" and d == "build")
            and not (rel_dir.startswith("android/app/build"))
        )
        for fname in sorted(filenames):
            full = os.path.join(dirpath, fname)
            if constitution.self_edit_path_reason(full):
                continue
            r = _rel(full)
            if pat:
                if not (fnmatch.fnmatchcase(r.lower(), pat) or fnmatch.fnmatchcase(fname.lower(), pat) or pat in r.lower()):
                    continue
            found.append(r)
            if len(found) >= _MAX_LIST_FILES:
                truncated = True
                break
        if truncated:
            break
    if not found:
        return f"No source files matched (subdir={subdir or '.'!r}, pattern={pattern or '*'!r})."
    out = "\n".join(found)
    if truncated:
        out += f"\n... (capped at {_MAX_LIST_FILES} files; narrow with subdir or pattern)"
    return out


def _read_file(path: str, start_line: int = 1, end_line: int = 200) -> str:
    full = _resolve_source_path(path, allow_dir=False)
    if not os.path.isfile(full):
        raise ToolError(f"File not found: {path}")
    with open(full, "r", encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    total = len(lines)
    if total == 0:
        return f"{_rel(full)} (empty file, 0 lines)"
    start = max(1, int(start_line or 1))
    end = int(end_line or (start + 199))
    if end < start:
        end = start
    if (end - start + 1) > _MAX_READ_LINES:
        end = start + _MAX_READ_LINES - 1
    end = min(end, total)
    slice_lines = [f"L{i}: {lines[i - 1]}" for i in range(start, end + 1)]
    header = f"{_rel(full)} (lines {start}-{end} of {total}):"
    return header + "\n" + "\n".join(slice_lines)


def _verify_constitution_if_touched(full: str, orig: str, existed: bool = True) -> None:
    if _rel(full) != "core/constitution.py":
        return
    try:
        chk = subprocess.run(
            [sys.executable, "-c", "from core import constitution; constitution.verify()"],
            cwd=_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            shell=False,
        )
    except Exception as exc:
        chk = None
        err_msg = str(exc)
    else:
        if chk.returncode == 0:
            return
        err_msg = (chk.stderr or chk.stdout or "fingerprint mismatch").strip()[:240]
    hint = ""
    try:
        dig = subprocess.run(
            [sys.executable, "-c", "from core import constitution; print(constitution._digest())"],
            cwd=_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            shell=False,
        )
        new_fp = (dig.stdout or "").strip()
        if new_fp:
            hint = f" Update FINGERPRINT in core/constitution.py to '{new_fp}' in the same edit."
    except Exception:
        pass
    if existed and orig is not None:
        with open(full, "w", encoding="utf-8") as f:
            f.write(orig)
    else:
        try:
            os.remove(full)
        except OSError:
            pass
    raise ToolError(f"constitution.verify() failed; rolled back core/constitution.py ({err_msg}).{hint}")


def _search_code(query: str, subdir: str = "", max_matches: int = 40) -> str:
    q = (query or "").strip()
    if not q:
        raise ToolError("query is required.")
    base = _resolve_source_path(subdir, allow_dir=True)
    if not os.path.isdir(base):
        raise ToolError(f"Directory not found: {subdir or '.'}")
    cap = max(1, min(int(max_matches or 40), 80))
    try:
        rx = re.compile(q, re.I)
    except re.error:
        rx = re.compile(re.escape(q), re.I)
    hits: List[str] = []
    truncated = False
    for dirpath, dirnames, filenames in os.walk(base):
        rel_dir = _rel(dirpath).replace("\\", "/")
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in _SKIP_DIRS
            and not (rel_dir == "android/app" and d == "build")
            and not rel_dir.startswith("android/app/build")
        )
        for fname in sorted(filenames):
            full = os.path.join(dirpath, fname)
            if constitution.self_edit_path_reason(full):
                continue
            r = _rel(full)
            try:
                with open(full, "r", encoding="utf-8", errors="ignore") as f:
                    for lineno, line in enumerate(f, 1):
                        if rx.search(line):
                            hits.append(f"{r}:{lineno}: {line.rstrip()[:180]}")
                            if len(hits) >= cap:
                                truncated = True
                                break
            except OSError:
                continue
            if truncated:
                break
        if truncated:
            break
    if not hits:
        return f"No matches for {q!r} under {subdir or '.'}."
    out = "\n".join(hits)
    if truncated:
        out += f"\n... (capped at {cap} matches; narrow query or subdir)"
    return out


def _edit_file(path: str, target: str, replacement: str, replace_all: bool = False) -> str:
    full = _resolve_source_path(path, allow_dir=False)
    if not os.path.isfile(full):
        raise ToolError(f"File not found: {path}")
    if not target:
        raise ToolError("target snippet must be non-empty.")
    with open(full, "r", encoding="utf-8") as f:
        orig = f.read()
    count = orig.count(target)
    if count == 0:
        raise ToolError(f"target snippet not found in {_rel(full)}. Read the file first and match exact text.")
    if count > 1 and not replace_all:
        raise ToolError(
            f"target snippet matched {count} places in {_rel(full)}. "
            "Include more surrounding lines to make it unique, or set replace_all=true."
        )
    updated = orig.replace(target, replacement or "") if replace_all else orig.replace(target, replacement or "", 1)
    with open(full, "w", encoding="utf-8") as f:
        f.write(updated)
    if full.endswith(".py"):
        try:
            py_compile.compile(full, doraise=True)
        except py_compile.PyCompileError as exc:
            with open(full, "w", encoding="utf-8") as f:
                f.write(orig)
            raise ToolError(f"Python syntax check failed; rolled back {_rel(full)}: {exc.msg}")
        _verify_constitution_if_touched(full, orig, existed=True)
    old_n = len(orig.splitlines())
    new_n = len(updated.splitlines())
    return (
        f"Edited {_rel(full)} ({old_n} -> {new_n} lines, {count if replace_all else 1} replacement(s)). "
        "Note: restart server to reload Python changes; UI edits apply on browser refresh."
    )


def _write_file(path: str, content: str, overwrite: bool = False) -> str:
    full = _resolve_source_path(path, allow_dir=False)
    existed = os.path.exists(full)
    if existed and not overwrite:
        raise ToolError(f"{_rel(full)} already exists. Pass overwrite=true or use self_edit_file.")
    orig = None
    if existed:
        if not os.path.isfile(full):
            raise ToolError(f"{_rel(full)} is not a regular file.")
        with open(full, "r", encoding="utf-8", errors="replace") as f:
            orig = f.read()
    os.makedirs(os.path.dirname(full), exist_ok=True)
    text = "" if content is None else str(content)
    with open(full, "w", encoding="utf-8") as f:
        f.write(text)
    if full.endswith(".py"):
        try:
            py_compile.compile(full, doraise=True)
        except py_compile.PyCompileError as exc:
            if existed and orig is not None:
                with open(full, "w", encoding="utf-8") as f:
                    f.write(orig)
            else:
                try:
                    os.remove(full)
                except OSError:
                    pass
            raise ToolError(f"Python syntax check failed; rolled back {_rel(full)}: {exc.msg}")
        _verify_constitution_if_touched(full, orig, existed=existed)
    verb = "Overwrote" if existed else "Created"
    return (
        f"{verb} {_rel(full)} ({len(text.splitlines())} lines). "
        "Note: restart server to reload Python changes; UI edits apply on browser refresh."
    )


def _git_diff(path: str = "") -> str:
    rel_target = ""
    if (path or "").strip():
        full = _resolve_source_path(path, allow_dir=True)
        rel_target = _rel(full)
    try:
        st_cmd = ["git", "status", "-s"] + ([rel_target] if rel_target and rel_target != "." else [])
        stat_cmd = ["git", "diff", "--stat"] + ([rel_target] if rel_target and rel_target != "." else [])
        diff_cmd = ["git", "diff"] + ([rel_target] if rel_target and rel_target != "." else [])
        st = subprocess.run(st_cmd, cwd=_ROOT, capture_output=True, text=True, timeout=10, shell=False)
        stat = subprocess.run(stat_cmd, cwd=_ROOT, capture_output=True, text=True, timeout=10, shell=False)
        diff = subprocess.run(diff_cmd, cwd=_ROOT, capture_output=True, text=True, timeout=10, shell=False)
    except Exception as exc:
        raise ToolError(f"git diff failed: {exc}")
    parts = [
        "STATUS:\n" + (st.stdout.strip() or "(clean)"),
        "STAT:\n" + (stat.stdout.strip() or "(no unstaged diffs)"),
    ]
    body = diff.stdout.strip()
    if body:
        if len(body) > _MAX_DIFF_CHARS:
            body = body[:_MAX_DIFF_CHARS] + "\n...(truncated)"
        parts.append("DIFF:\n" + body)
    return "\n\n".join(parts)


def _run_tests(target: str = "tests/test_mission_control.py") -> str:
    raw = (target or "tests/test_mission_control.py").strip()
    if _SHELL_META_RE.search(raw):
        raise ToolError("Invalid characters in test target.")
    candidate = os.path.expanduser(raw)
    if not os.path.isabs(candidate):
        candidate = os.path.join(_ROOT, candidate)
    resolved = os.path.realpath(candidate)
    tests_root = os.path.realpath(os.path.join(_ROOT, "tests"))
    try:
        if os.path.commonpath([resolved, tests_root]) != tests_root:
            raise ToolError("self_run_tests target must be inside tests/.")
    except ValueError:
        raise ToolError("self_run_tests target must be inside tests/.")
    reason = constitution.self_edit_path_reason(resolved)
    if reason:
        raise ToolError(f"Refused: {reason}.")
    if not os.path.exists(resolved):
        raise ToolError(f"Test target not found: {raw}")
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", resolved],
            cwd=_ROOT,
            capture_output=True,
            text=True,
            timeout=60,
            shell=False,
        )
    except subprocess.TimeoutExpired:
        raise ToolError("pytest timed out after 60s.")
    except Exception as exc:
        raise ToolError(f"pytest failed to launch: {exc}")
    combined = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
    if len(combined) > _MAX_TEST_CHARS:
        combined = "...(truncated)\n" + combined[-_MAX_TEST_CHARS:]
    return f"Exit code: {proc.returncode}\n{combined or '(no output)'}"


def make_tools() -> List[Tool]:
    return [
        Tool(
            name="self_list_files",
            description="List Kaki's own non-secret source files (excludes .env, settings, data, .git, .venv).",
            parameters={
                "type": "object",
                "properties": {
                    "subdir": {"type": "string", "description": "Optional repo subdirectory, e.g. 'core', 'tools', 'ui'."},
                    "pattern": {"type": "string", "description": "Optional substring or glob filter, e.g. '*.py'."},
                },
            },
            handler=lambda args: _list_files(args.get("subdir", ""), args.get("pattern", "")),
            requires_approval=False,
            source="self_edit",
        ),
        Tool(
            name="self_search_code",
            description="Search Kaki's own non-secret source code by regex or text (returns file:line: snippet).",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Case-insensitive regex or substring to find."},
                    "subdir": {"type": "string", "description": "Optional repo subdirectory to narrow search."},
                    "max_matches": {"type": "integer", "description": "Max hits to return (1-80, default 40)."},
                },
                "required": ["query"],
            },
            handler=lambda args: _search_code(
                args["query"],
                args.get("subdir", ""),
                args.get("max_matches", 40),
            ),
            requires_approval=False,
            source="self_edit",
        ),
        Tool(
            name="self_read_file",
            description="Read lines from one of Kaki's non-secret source files (max 250 lines per call).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Repo-relative source path, e.g. 'core/agent.py'."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line (default 200)."},
                },
                "required": ["path"],
            },
            handler=lambda args: _read_file(
                args["path"],
                args.get("start_line", 1),
                args.get("end_line", 200),
            ),
            requires_approval=False,
            source="self_edit",
        ),
        Tool(
            name="self_edit_file",
            description="Replace exact target text in one of Kaki's source files; auto-validates and rolls back bad Python syntax.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string", "description": "Exact existing snippet to replace."},
                    "replacement": {"type": "string", "description": "Drop-in replacement text."},
                    "replace_all": {"type": "boolean", "description": "Replace all matches instead of requiring uniqueness."},
                },
                "required": ["path", "target", "replacement"],
            },
            handler=lambda args: _edit_file(
                args["path"],
                args["target"],
                args["replacement"],
                bool(args.get("replace_all", False)),
            ),
            requires_approval=True,
            source="self_edit",
        ),
        Tool(
            name="self_write_file",
            description="Create or overwrite one of Kaki's non-secret source files; validates Python syntax and rolls back on error.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "overwrite": {"type": "boolean"},
                },
                "required": ["path", "content"],
            },
            handler=lambda args: _write_file(
                args["path"],
                args["content"],
                bool(args.get("overwrite", False)),
            ),
            requires_approval=True,
            source="self_edit",
        ),
        Tool(
            name="self_git_diff",
            description="Show git status and diff for Kaki's source repository (optionally scoped to one path).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                },
            },
            handler=lambda args: _git_diff(args.get("path", "")),
            requires_approval=False,
            source="self_edit",
        ),
        Tool(
            name="self_run_tests",
            description="Run pytest on a file or directory inside tests/ to verify Kaki source edits.",
            parameters={
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Path inside tests/, default 'tests/test_mission_control.py'."},
                },
            },
            handler=lambda args: _run_tests(args.get("target", "tests/test_mission_control.py")),
            requires_approval=True,
            source="self_edit",
        ),
    ]
