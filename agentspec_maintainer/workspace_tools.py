# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Sandboxed coding workspace tools with path jailing, diff caps, AST security, and schema parity."""

from __future__ import annotations

import ast
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rul_codegraph_mcp.ast_graph import DEFAULT_IGNORED_DIRS

from .gates import check_py_ts_schema_parity, scan_file_security

DEFAULT_MAX_CHANGED_FILES = 50
DEFAULT_MAX_CHANGED_LINES = 2000
HARD_MAX_CHANGED_FILES = 100
HARD_MAX_CHANGED_LINES = 2000

_ALLOWED_EXTENSIONS = frozenset({".py", ".ts", ".tsx", ".yaml", ".yml", ".json", ".toml", ".md"})


@dataclass(frozen=True)
class ToolResult:
    """Structured result returned by every workspace tool invocation."""

    ok: bool
    message: str


@dataclass(frozen=True)
class DiffStats:
    """Accurate git diff stats counting staged, unstaged, and untracked subdir files."""

    changed_files: list[str]
    added_lines: int
    deleted_lines: int

    @property
    def total_changed_lines(self) -> int:
        return self.added_lines + self.deleted_lines


def _unquote_git_path(raw: str) -> str:
    text = raw.strip()
    if len(text) >= 2 and text.startswith('"') and text.endswith('"'):
        return text[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return text


class CodingWorkspaceTools:
    """Sandboxed file/git toolset jailed strictly inside `workspace_root`."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        allowed_prefix: str = "",
        max_changed_files: int = DEFAULT_MAX_CHANGED_FILES,
        max_changed_lines: int = DEFAULT_MAX_CHANGED_LINES,
    ) -> None:
        self.root = Path(workspace_root).resolve()
        self.allowed_prefix = allowed_prefix.strip("/").replace("\\", "/")
        self.max_changed_files = min(max(1, int(max_changed_files)), HARD_MAX_CHANGED_FILES)
        self.max_changed_lines = min(max(1, int(max_changed_lines)), HARD_MAX_CHANGED_LINES)

    def _resolve_path(self, rel_path: str, *, for_write: bool = False) -> Path | None:
        if not rel_path or rel_path.startswith("/") or ".." in Path(rel_path).parts:
            return None
        candidate = (self.root / rel_path).resolve()
        try:
            rel = candidate.relative_to(self.root)
        except ValueError:
            return None
        rel_posix = rel.as_posix()
        if rel_posix == ".git" or rel_posix.startswith(".git/"):
            return None
        if for_write:
            if self.allowed_prefix and not (
                rel_posix == self.allowed_prefix or rel_posix.startswith(self.allowed_prefix + "/")
            ):
                return None
            if candidate.suffix.lower() not in _ALLOWED_EXTENSIONS:
                return None
        return candidate

    def _is_ignored(self, path: Path) -> bool:
        try:
            parts = path.relative_to(self.root).parts
        except ValueError:
            return True
        return any(p in DEFAULT_IGNORED_DIRS for p in parts)

    def _validate_python_content(self, target: Path, content: str) -> str | None:
        if target.suffix.lower() != ".py":
            return None
        try:
            ast.parse(content, filename=str(target))
        except SyntaxError as exc:
            return f"Python syntax error: {exc.msg} (line {exc.lineno})"
        tmp = target.with_name(f".{target.name}.security_check.tmp")
        try:
            tmp.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(content, encoding="utf-8")
            findings = scan_file_security(tmp)
        finally:
            if tmp.exists():
                tmp.unlink()
        if findings:
            return "Blocked by AST Bandit security guard: " + "; ".join(findings[:3])
        return None

    def list_files(self, subdir: str = "", limit: int = 200) -> ToolResult:
        base = self.root if not subdir else self._resolve_path(subdir)
        if base is None or not base.is_dir():
            return ToolResult(False, f"Invalid or missing directory: {subdir!r}")
        items: list[str] = []
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in DEFAULT_IGNORED_DIRS)
            for fname in sorted(filenames):
                fpath = Path(dirpath) / fname
                if not self._is_ignored(fpath):
                    items.append(fpath.relative_to(self.root).as_posix())
                    if len(items) >= max(1, limit):
                        return ToolResult(True, "\n".join(items))
        return ToolResult(True, "\n".join(items))

    def search_code(self, pattern: str, subdir: str = "", max_hits: int = 50) -> ToolResult:
        if not pattern:
            return ToolResult(False, "pattern must not be empty")
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            return ToolResult(False, f"Invalid regex pattern: {exc}")
        base = self.root if not subdir else self._resolve_path(subdir)
        if base is None or not base.is_dir():
            return ToolResult(False, f"Invalid or missing directory: {subdir!r}")
        hits: list[str] = []
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in DEFAULT_IGNORED_DIRS)
            for fname in sorted(filenames):
                fpath = Path(dirpath) / fname
                if fpath.suffix.lower() not in _ALLOWED_EXTENSIONS or self._is_ignored(fpath):
                    continue
                try:
                    lines = fpath.read_text(encoding="utf-8").splitlines()
                except (UnicodeDecodeError, OSError):
                    continue
                rel = fpath.relative_to(self.root).as_posix()
                for lineno, text in enumerate(lines, start=1):
                    if regex.search(text):
                        hits.append(f"{rel}:{lineno}: {text[:160]}")
                        if len(hits) >= max(1, max_hits):
                            return ToolResult(True, "\n".join(hits))
        return ToolResult(True, "\n".join(hits) if hits else "(no matches)")

    def read_file(self, rel_path: str, start_line: int = 1, end_line: int = 250) -> ToolResult:
        target = self._resolve_path(rel_path)
        if target is None or not target.is_file():
            return ToolResult(False, f"File not found or outside sandbox: {rel_path!r}")
        lines = target.read_text(encoding="utf-8").splitlines()
        lo = max(1, int(start_line))
        hi = min(len(lines), max(lo, int(end_line)))
        numbered = [f"{idx}: {lines[idx - 1]}" for idx in range(lo, hi + 1)]
        return ToolResult(True, "\n".join(numbered))

    def edit_file(self, rel_path: str, old_text: str, new_text: str) -> ToolResult:
        target = self._resolve_path(rel_path, for_write=True)
        if target is None or not target.is_file():
            return ToolResult(False, f"Cannot edit file (missing or outside sandbox): {rel_path!r}")
        if not old_text:
            return ToolResult(False, "old_text must not be empty")
        current = target.read_text(encoding="utf-8")
        count = current.count(old_text)
        if count != 1:
            return ToolResult(False, f"old_text must match exactly once (matched {count})")
        updated = current.replace(old_text, new_text, 1)
        sec_err = self._validate_python_content(target, updated)
        if sec_err:
            return ToolResult(False, sec_err)
        target.write_text(updated, encoding="utf-8")
        return ToolResult(True, f"Updated {rel_path}")

    def create_file(self, rel_path: str, content: str) -> ToolResult:
        target = self._resolve_path(rel_path, for_write=True)
        if target is None:
            return ToolResult(False, f"Path rejected by sandbox: {rel_path!r}")
        if target.exists():
            return ToolResult(False, f"File already exists: {rel_path!r}")
        sec_err = self._validate_python_content(target, content)
        if sec_err:
            return ToolResult(False, sec_err)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return ToolResult(True, f"Created {rel_path}")

    def delete_file(self, rel_path: str) -> ToolResult:
        target = self._resolve_path(rel_path, for_write=True)
        if target is None or not target.is_file():
            return ToolResult(False, f"Cannot delete file: {rel_path!r}")
        target.unlink()
        return ToolResult(True, f"Deleted {rel_path}")

    def move_file(self, src_rel: str, dst_rel: str) -> ToolResult:
        src = self._resolve_path(src_rel, for_write=True)
        dst = self._resolve_path(dst_rel, for_write=True)
        if src is None or not src.is_file():
            return ToolResult(False, f"Source file missing or rejected: {src_rel!r}")
        if dst is None or dst.exists():
            return ToolResult(False, f"Destination invalid or already exists: {dst_rel!r}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)
        return ToolResult(True, f"Moved {src_rel} -> {dst_rel}")

    def revert_file(self, rel_path: str) -> ToolResult:
        target = self._resolve_path(rel_path, for_write=True)
        if target is None:
            return ToolResult(False, f"Path rejected by sandbox: {rel_path!r}")
        res = subprocess.run(
            ["git", "-C", str(self.root), "checkout", "--", rel_path],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        if res.returncode == 0:
            return ToolResult(True, f"Reverted {rel_path}")
        if target.is_file():
            status = subprocess.run(
                ["git", "-C", str(self.root), "ls-files", "--error-unmatch", rel_path],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
            if status.returncode != 0:
                target.unlink()
                return ToolResult(True, f"Removed untracked {rel_path}")
        return ToolResult(False, f"git revert failed for {rel_path}: {res.stderr.strip()}")

    def git_diff_stats(self) -> DiffStats:
        """Compute accurate changed files & line counts using `git status --porcelain -uall`."""
        status_proc = subprocess.run(
            ["git", "-C", str(self.root), "status", "--porcelain", "-uall"],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        files: list[str] = []
        seen: set[str] = set()
        untracked: list[str] = []
        for raw in status_proc.stdout.splitlines():
            line = raw.rstrip("\r")
            if len(line) <= 3:
                continue
            code = line[:2]
            rel_path = _unquote_git_path(line[3:].split(" -> ")[-1])
            if code == "??":
                fpath = self.root / rel_path
                if fpath.is_dir():
                    for dirpath, dirnames, filenames in os.walk(fpath):
                        dirnames[:] = sorted(d for d in dirnames if d not in DEFAULT_IGNORED_DIRS)
                        for fname in sorted(filenames):
                            child = Path(dirpath) / fname
                            if child.is_file() and not self._is_ignored(child):
                                child_rel = child.relative_to(self.root).as_posix()
                                if child_rel not in seen:
                                    seen.add(child_rel)
                                    files.append(child_rel)
                                    untracked.append(child_rel)
                elif fpath.is_file():
                    if rel_path not in seen:
                        seen.add(rel_path)
                        files.append(rel_path)
                        untracked.append(rel_path)
            elif rel_path not in seen:
                seen.add(rel_path)
                files.append(rel_path)

        head_diff = subprocess.run(
            ["git", "-C", str(self.root), "diff", "HEAD", "--numstat"],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        numstat_out = (
            head_diff.stdout
            if head_diff.returncode == 0
            else subprocess.run(
                ["git", "-C", str(self.root), "diff", "--numstat"],
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            ).stdout
        )
        added = 0
        deleted = 0
        for line in numstat_out.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2:
                added += int(parts[0]) if parts[0].isdigit() else 0
                deleted += int(parts[1]) if parts[1].isdigit() else 0
        for rel in untracked:
            fpath = self.root / rel
            if fpath.is_file():
                try:
                    added += len(fpath.read_text(encoding="utf-8").splitlines())
                except (UnicodeDecodeError, OSError):
                    pass
        return DiffStats(changed_files=files, added_lines=added, deleted_lines=deleted)

    def git_diff_summary(self) -> ToolResult:
        stats = self.git_diff_stats()
        within_cap = (
            len(stats.changed_files) <= self.max_changed_files
            and stats.total_changed_lines <= self.max_changed_lines
        )
        summary = (
            f"Changed files ({len(stats.changed_files)}/{self.max_changed_files}): "
            f"{', '.join(stats.changed_files)} | +{stats.added_lines}/-{stats.deleted_lines} "
            f"(total {stats.total_changed_lines}/{self.max_changed_lines} lines)"
        )
        return ToolResult(within_cap, summary)

    def check_schema_parity(self) -> dict[str, Any]:
        """Run `pyagentspec <-> tsagentspec` schema parity check against `workspace_root`."""
        return check_py_ts_schema_parity(fork_dir=self.root)

    def dispatch(self, name: str, args: dict[str, Any]) -> ToolResult:
        """Dispatch a JSON tool call from the optimizer agent loop."""
        if name == "list_files":
            return self.list_files(str(args.get("subdir", "")), int(args.get("limit", 200)))
        if name == "search_code":
            return self.search_code(
                str(args.get("pattern", "")),
                str(args.get("subdir", "")),
                int(args.get("max_hits", 50)),
            )
        if name == "read_file":
            return self.read_file(
                str(args.get("path", "")),
                int(args.get("start_line", 1)),
                int(args.get("end_line", 250)),
            )
        if name == "edit_file":
            return self.edit_file(
                str(args.get("path", "")),
                str(args.get("old_text", "")),
                str(args.get("new_text", "")),
            )
        if name == "create_file":
            return self.create_file(str(args.get("path", "")), str(args.get("content", "")))
        if name == "delete_file":
            return self.delete_file(str(args.get("path", "")))
        if name == "move_file":
            return self.move_file(str(args.get("src", "")), str(args.get("dst", "")))
        if name == "revert_file":
            return self.revert_file(str(args.get("path", "")))
        if name == "git_diff_summary":
            return self.git_diff_summary()
        return ToolResult(False, f"Unknown workspace tool: {name!r}")
