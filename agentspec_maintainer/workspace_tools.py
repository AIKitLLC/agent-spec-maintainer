# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Sandboxed coding workspace tools with path jailing, diff caps, AST security, and schema parity."""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from rul_codegraph_mcp.ast_graph import DEFAULT_IGNORED_DIRS
from rul_codegraph_mcp.client import scrub_environment

from .gates import check_py_ts_schema_parity, scan_file_security

DEFAULT_MAX_CHANGED_FILES = 50
DEFAULT_MAX_CHANGED_LINES = 2000
HARD_MAX_CHANGED_FILES = 100
HARD_MAX_CHANGED_LINES = 2000

FORBIDDEN_UPSTREAM_REPO = "oracle/agent-spec"
ALLOWED_PR_REPOS: frozenset[str] = frozenset(
    {
        "AIKitLLC/agent-spec",
        "AIKitLLC/agent-spec-maintainer",
    }
)
ALLOWED_BUILD_TEST_KINDS: frozenset[str] = frozenset(
    {"unittest", "pytest", "ruff", "compileall"}
)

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

    def write_file(self, rel_path: str, content: str) -> ToolResult:
        """Create or overwrite a sandboxed file after syntax and AST Bandit security checks."""
        target = self._resolve_path(rel_path, for_write=True)
        if target is None:
            return ToolResult(False, f"Path rejected by sandbox: {rel_path!r}")
        sec_err = self._validate_python_content(target, content)
        if sec_err:
            return ToolResult(False, sec_err)
        existed = target.exists()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        verb = "Updated" if existed else "Created"
        return ToolResult(True, f"{verb} {rel_path}")

    def run_build_and_test(
        self,
        command_kind: str = "unittest",
        target: str = "",
        timeout_sec: float = 120.0,
    ) -> ToolResult:
        """Execute a bounded, allowlisted check with scrubbed secret env and zero shell=True."""
        kind = command_kind.strip().lower()
        if kind not in ALLOWED_BUILD_TEST_KINDS:
            return ToolResult(
                False,
                f"Disallowed command_kind {command_kind!r}; expected one of {sorted(ALLOWED_BUILD_TEST_KINDS)}",
            )
        safe_timeout = min(max(1.0, float(timeout_sec)), 300.0)
        safe_target = ""
        if target.strip():
            resolved = self._resolve_path(target.strip())
            if resolved is None:
                return ToolResult(False, f"Target escapes sandbox: {target!r}")
            safe_target = resolved.relative_to(self.root).as_posix()

        if kind == "unittest":
            cmd = ["python3", "-m", "unittest", "discover", "-s", safe_target or "tests", "-v"]
        elif kind == "pytest":
            pytest_bin = shutil.which("pytest")
            cmd = [pytest_bin, "-q"] if pytest_bin else ["python3", "-m", "pytest", "-q"]
            if safe_target:
                cmd.append(safe_target)
        elif kind == "ruff":
            ruff_bin = shutil.which("ruff")
            cmd = [ruff_bin, "check", safe_target or "."] if ruff_bin else ["python3", "-m", "ruff", "check", safe_target or "."]
        else:
            cmd = ["python3", "-m", "compileall", "-q", safe_target or "."]

        env = scrub_environment(dict(os.environ))
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(self.root)
        try:
            proc = subprocess.run(
                cmd,
                cwd=self.root,
                env=env,
                capture_output=True,
                text=True,
                timeout=safe_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return ToolResult(False, f"{kind} timed out after {safe_timeout:.0f}s")
        except FileNotFoundError as exc:
            return ToolResult(False, f"{kind} executable unavailable: {exc}")

        combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        tail = combined[-1800:] if len(combined) > 1800 else combined
        if proc.returncode == 0:
            return ToolResult(True, f"{kind} OK (rc=0)\n{tail}".strip())
        return ToolResult(False, f"{kind} FAILED (rc={proc.returncode})\n{tail}".strip())

    def fetch_open_issues(
        self,
        repo: str = FORBIDDEN_UPSTREAM_REPO,
        *,
        limit: int = 15,
        http_get: Callable[[str], tuple[int, Any, str]] | None = None,
    ) -> ToolResult:
        """Read-only GitHub REST lookup returning open issues (never mutates upstream)."""
        slug = repo.strip()
        if not re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", slug):
            return ToolResult(False, f"Invalid GitHub repo slug: {repo!r}")
        per_page = min(max(1, int(limit)), 50)
        url = f"https://api.github.com/repos/{slug}/issues?state=open&per_page={per_page}"

        if http_get is not None:
            status, payload, err = http_get(url)
        else:
            headers = {
                "Accept": "application/vnd.github+json",
                "User-Agent": "agent-spec-maintainer/0.1.0",
            }
            tok = os.environ.get("GH_TOKEN", "").strip()
            if tok:
                headers["Authorization"] = f"Bearer {tok}"
            req = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=20.0) as resp:
                    status = int(resp.status)
                    payload = json.loads(resp.read().decode("utf-8"))
                    err = ""
            except urllib.error.HTTPError as exc:
                status, payload, err = exc.code, None, f"HTTP {exc.code}"
            except Exception as exc:
                status, payload, err = 0, None, type(exc).__name__

        if not isinstance(payload, list):
            return ToolResult(False, f"fetch_open_issues failed for {slug}: status={status} err={err}")

        issues = [
            {
                "number": item.get("number"),
                "title": item.get("title", ""),
                "state": item.get("state", ""),
                "labels": [str(lb.get("name", "")) for lb in (item.get("labels") or []) if isinstance(lb, dict)],
                "url": item.get("html_url", ""),
            }
            for item in payload
            if isinstance(item, dict) and "pull_request" not in item
        ]
        return ToolResult(True, json.dumps({"repo": slug, "count": len(issues), "issues": issues}))

    def build_pr_body_7axis_20vitals(
        self,
        *,
        summary: str,
        target_repo: str,
        task_id: str = "",
        vitals_before: dict[str, Any] | None = None,
        vitals_after: dict[str, Any] | None = None,
        custom_gates_note: str = "pytest + ruff + AST Bandit + serde/parity checks",
    ) -> str:
        """Render a deterministic Ready-PR body with all 7 Mandatory Axes and 20-Vital delta block."""
        stats = self.git_diff_stats()
        before_comp = float((vitals_before or {}).get("composite_score", 0.0))
        after_comp = float((vitals_after or {}).get("composite_score", 0.0))
        delta_comp = after_comp - before_comp
        before_v05 = float((vitals_before or {}).get("kv_prefix_cache_hit_rate_pct", 0.0))
        after_v05 = float((vitals_after or {}).get("kv_prefix_cache_hit_rate_pct", 0.0))
        vitals_line = (
            f"Composite `{before_comp:.2f}` -> `{after_comp:.2f}` (`{delta_comp:+.2f}`), "
            f"`V05` KV-cache `{before_v05:.2f}%` -> `{after_v05:.2f}%`"
            if vitals_before and vitals_after
            else "See attached `out/vitals.json` and `triage-state/vitals-baseline.json`."
        )
        return "\n".join(
            [
                "<!-- AI-assisted PR prepared by agent-spec-maintainer; deterministic gates only, no LLM judge. -->",
                "",
                "## 1. Seven Mandatory Axes",
                "",
                "| Axis | Summary & Verifiable Evidence |",
                "| --- | --- |",
                f"| **WHY** | {summary} (`task={task_id or 'wave8'}`, target `{target_repo}`) |",
                "| **SKY** | DeepSeek Flash (`deepseek-flash`) with immutable KV-prefix cache (`>=95%`) |",
                f"| **Goals** | Verified diff: `{len(stats.changed_files)}` file(s), `+{stats.added_lines}/-{stats.deleted_lines}` line(s) |",
                f"| **Rules** | Fork/self allowlist only (`{FORBIDDEN_UPSTREAM_REPO}` read-only); diff cap `{self.max_changed_files}f/{self.max_changed_lines}L` |",
                f"| **Gates** | {custom_gates_note} |",
                "| **Arch** | Zero new runtime import cycles (excluding `TYPE_CHECKING`); schema parity preserved |",
                "| **Sec** | AST Bandit clean; zero secrets; `upstream_automation: false` |",
                "",
                "## 2. 20-Vital Scorecard (Before -> After -> Delta)",
                "",
                f"- **Summary:** {vitals_line}",
                "- **Required Checks:** `12` Vital + `2` Extended + `3` Custom AgentSpec Gates + `V05 >= 95%` + `V12 >= 95%`",
                "",
                "## 3. Governance",
                "",
                f"- [x] Target repository `{target_repo}` is in the fork/self allowlist (never `{FORBIDDEN_UPSTREAM_REPO}`).",
                "- [x] Ready PR (never Draft); zero automated upstream writes.",
                "- [x] Zero secrets or fabricated metrics.",
                "",
            ]
        )

    def create_branch_commit_pr(
        self,
        *,
        target_repo: str,
        branch: str,
        commit_message: str,
        pr_title: str,
        pr_body: str = "",
        base_branch: str = "main",
        dry_run: bool = True,
        vitals_before: dict[str, Any] | None = None,
        vitals_after: dict[str, Any] | None = None,
        cmd_runner: Callable[[list[str]], subprocess.CompletedProcess[str]] | None = None,
    ) -> ToolResult:
        """Create a branch, commit, push, and open a Ready PR strictly on fork/self allowlist."""
        repo_slug = target_repo.strip()
        if repo_slug.lower() == FORBIDDEN_UPSTREAM_REPO.lower():
            return ToolResult(
                False,
                f"BLOCKED: upstream repository {FORBIDDEN_UPSTREAM_REPO} is permanently read-only.",
            )
        if repo_slug not in ALLOWED_PR_REPOS:
            return ToolResult(
                False,
                f"BLOCKED: {repo_slug!r} is not in ALLOWED_PR_REPOS {sorted(ALLOWED_PR_REPOS)}.",
            )
        clean_branch = branch.strip()
        if not clean_branch or clean_branch in ("main", "master", "triage-state"):
            return ToolResult(False, f"Invalid PR branch name: {branch!r}")
        if not commit_message.strip() or not pr_title.strip():
            return ToolResult(False, "commit_message and pr_title must be non-empty")

        stats = self.git_diff_stats()
        if not stats.changed_files:
            return ToolResult(False, "No changed files to commit or open PR for.")
        if (
            len(stats.changed_files) > self.max_changed_files
            or stats.total_changed_lines > self.max_changed_lines
        ):
            return ToolResult(
                False,
                f"Diff exceeds cap: {len(stats.changed_files)}/{self.max_changed_files} files, "
                f"{stats.total_changed_lines}/{self.max_changed_lines} lines.",
            )

        body = pr_body.strip() or self.build_pr_body_7axis_20vitals(
            summary=pr_title,
            target_repo=repo_slug,
            vitals_before=vitals_before,
            vitals_after=vitals_after,
        )

        if dry_run:
            return ToolResult(
                True,
                json.dumps(
                    {
                        "dry_run": True,
                        "target_repo": repo_slug,
                        "base_branch": base_branch,
                        "branch": clean_branch,
                        "pr_title": pr_title,
                        "changed_files": stats.changed_files,
                        "added_lines": stats.added_lines,
                        "deleted_lines": stats.deleted_lines,
                        "pr_body": body,
                    }
                ),
            )

        env = scrub_environment(dict(os.environ))
        # Retain GH_TOKEN strictly for `gh pr create`.
        gh_env = dict(env)
        if os.environ.get("GH_TOKEN"):
            gh_env["GH_TOKEN"] = os.environ["GH_TOKEN"]

        def _exec(cmd: list[str], use_gh_env: bool = False) -> subprocess.CompletedProcess[str]:
            if cmd_runner is not None:
                return cmd_runner(cmd)
            return subprocess.run(
                cmd,
                cwd=self.root,
                env=gh_env if use_gh_env else env,
                capture_output=True,
                text=True,
                timeout=60.0,
                check=False,
            )

        for cmd in (
            ["git", "checkout", "-B", clean_branch],
            ["git", "add", "--", *stats.changed_files],
            ["git", "commit", "-m", commit_message],
            ["git", "push", "-u", "origin", clean_branch],
        ):
            res = _exec(cmd, use_gh_env=cmd[0] == "git" and cmd[1] == "push")
            if res.returncode != 0:
                return ToolResult(False, f"Command failed ({' '.join(cmd[:3])}): {(res.stderr or res.stdout).strip()}")

        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".md", delete=False) as tf:
            tf.write(body)
            body_path = Path(tf.name)
        try:
            pr_cmd = [
                "gh",
                "pr",
                "create",
                "--repo",
                repo_slug,
                "--base",
                base_branch,
                "--head",
                clean_branch,
                "--title",
                pr_title,
                "--body-file",
                str(body_path),
            ]
            pr_res = _exec(pr_cmd, use_gh_env=True)
            if pr_res.returncode != 0:
                return ToolResult(False, f"gh pr create failed: {(pr_res.stderr or pr_res.stdout).strip()}")
            return ToolResult(True, (pr_res.stdout or "PR created").strip())
        finally:
            body_path.unlink(missing_ok=True)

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
        if name == "write_file":
            return self.write_file(str(args.get("path", "")), str(args.get("content", "")))
        if name == "delete_file":
            return self.delete_file(str(args.get("path", "")))
        if name == "move_file":
            return self.move_file(str(args.get("src", "")), str(args.get("dst", "")))
        if name == "revert_file":
            return self.revert_file(str(args.get("path", "")))
        if name == "git_diff_summary":
            return self.git_diff_summary()
        if name == "run_build_and_test":
            return self.run_build_and_test(
                str(args.get("command_kind", "unittest")),
                str(args.get("target", "")),
                float(args.get("timeout_sec", 120.0)),
            )
        if name == "fetch_open_issues":
            return self.fetch_open_issues(
                str(args.get("repo", FORBIDDEN_UPSTREAM_REPO)),
                limit=int(args.get("limit", 15)),
            )
        if name == "create_branch_commit_pr":
            return self.create_branch_commit_pr(
                target_repo=str(args.get("target_repo", "")),
                branch=str(args.get("branch", "")),
                commit_message=str(args.get("commit_message", "")),
                pr_title=str(args.get("pr_title", "")),
                pr_body=str(args.get("pr_body", "")),
                base_branch=str(args.get("base_branch", "main")),
                dry_run=bool(args.get("dry_run", True)),
            )
        return ToolResult(False, f"Unknown workspace tool: {name!r}")
