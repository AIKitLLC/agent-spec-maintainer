# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Unit tests for sandboxed CodingWorkspaceTools, security guard, and -uall diff stats."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from agentspec_maintainer.workspace_tools import CodingWorkspaceTools


class WorkspaceToolsTest(unittest.TestCase):
    def test_crud_sandbox_and_ast_bandit_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = CodingWorkspaceTools(root, allowed_prefix="pkg")

            # Outside sandbox / allowed prefix rejected
            self.assertFalse(tools.create_file("../escape.py", "x = 1\n").ok)
            self.assertFalse(tools.create_file("other/a.py", "x = 1\n").ok)

            # Banned AST pattern rejected
            bad_kw = "sh" + "ell=True"
            blocked = tools.create_file("pkg/bad.py", f"import subprocess\nsubprocess.run(['ls'], {bad_kw})\n")
            self.assertFalse(blocked.ok)
            self.assertIn("Bandit", blocked.message)

            # Valid create, list, search, read, edit, move, delete
            self.assertTrue(tools.create_file("pkg/mod_a.py", "def greet() -> str:\n    return 'hi'\n").ok)
            self.assertIn("pkg/mod_a.py", tools.list_files("pkg").message)
            self.assertIn("def greet", tools.search_code("greet").message)
            self.assertIn("1: def greet", tools.read_file("pkg/mod_a.py").message)
            self.assertTrue(tools.edit_file("pkg/mod_a.py", "'hi'", "'hello'").ok)
            self.assertTrue(tools.move_file("pkg/mod_a.py", "pkg/sub/mod_b.py").ok)
            self.assertTrue(tools.delete_file("pkg/sub/mod_b.py").ok)

    def test_git_diff_stats_counts_untracked_subdir_files_and_staged_edits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def git(*args: str) -> None:
                res = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
                self.assertEqual(res.returncode, 0, res.stderr)

            git("init")
            git("config", "user.email", "test@example.invalid")
            git("config", "user.name", "Test User")
            existing = root / "pkg" / "existing.py"
            existing.parent.mkdir(parents=True)
            existing.write_text("x = 1\n", encoding="utf-8")
            git("add", ".")
            git("commit", "-m", "init")

            # Staged edit (+2/-1) + brand-new untracked subdirectory with 2 files (2 + 3 = 5 lines)
            existing.write_text("x = 2\ny = 3\n", encoding="utf-8")
            git("add", "pkg/existing.py")
            sub = root / "pkg" / "internal"
            sub.mkdir(parents=True)
            (sub / "a.py").write_text("a = 1\nb = 2\n", encoding="utf-8")
            (sub / "b.py").write_text("def ok():\n    return True\n# end\n", encoding="utf-8")

            tools = CodingWorkspaceTools(root, allowed_prefix="pkg")
            stats = tools.git_diff_stats()
            self.assertEqual(len(stats.changed_files), 3, stats.changed_files)
            self.assertIn("pkg/internal/a.py", stats.changed_files)
            self.assertIn("pkg/internal/b.py", stats.changed_files)
            self.assertEqual(stats.added_lines, 7)
            self.assertEqual(stats.deleted_lines, 1)
            self.assertTrue(tools.git_diff_summary().ok)

            # Revert untracked file cleanly
            self.assertTrue(tools.revert_file("pkg/internal/a.py").ok)
            self.assertFalse((sub / "a.py").exists())

    def test_write_file_and_run_build_and_test_allowlist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = CodingWorkspaceTools(root, allowed_prefix="pkg")
            self.assertTrue(tools.write_file("pkg/new_mod.py", "VAL = 1\n").ok)
            self.assertTrue(tools.write_file("pkg/new_mod.py", "VAL = 2\n").ok)
            self.assertIn("VAL = 2", tools.read_file("pkg/new_mod.py").message)

            bad_cmd = tools.run_build_and_test("rm -rf /")
            self.assertFalse(bad_cmd.ok)
            self.assertIn("Disallowed", bad_cmd.message)

            escape = tools.run_build_and_test("compileall", target="../outside")
            self.assertFalse(escape.ok)
            self.assertIn("escapes sandbox", escape.message)

            ok_compile = tools.run_build_and_test("compileall", target="pkg")
            self.assertTrue(ok_compile.ok, ok_compile.message)

    def test_fetch_open_issues_filters_pull_requests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tools = CodingWorkspaceTools(tmp)

            def fake_get(_url: str):
                return (
                    200,
                    [
                        {"number": 42, "title": "Fix parity bug", "state": "open", "labels": [{"name": "bug"}], "html_url": "https://example.invalid/42"},
                        {"number": 43, "title": "Draft PR", "state": "open", "pull_request": {}, "html_url": "https://example.invalid/43"},
                    ],
                    "",
                )

            res = tools.fetch_open_issues("oracle/agent-spec", limit=10, http_get=fake_get)
            self.assertTrue(res.ok, res.message)
            self.assertIn('"count": 1', res.message)
            self.assertIn("Fix parity bug", res.message)
            self.assertNotIn("Draft PR", res.message)

    def test_create_branch_commit_pr_blocks_upstream_and_emits_7axis_20vitals(self) -> None:
        import json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def git(*args: str) -> None:
                res = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
                self.assertEqual(res.returncode, 0, res.stderr)

            git("init")
            git("config", "user.email", "test@example.invalid")
            git("config", "user.name", "Test User")
            (root / "pkg").mkdir()
            (root / "pkg" / "mod.py").write_text("X = 1\n", encoding="utf-8")
            git("add", ".")
            git("commit", "-m", "init")
            (root / "pkg" / "mod.py").write_text("X = 2\n", encoding="utf-8")

            tools = CodingWorkspaceTools(root, allowed_prefix="pkg")
            blocked_up = tools.create_branch_commit_pr(
                target_repo="oracle/agent-spec",
                branch="auto/fix-1",
                commit_message="fix",
                pr_title="fix",
                dry_run=True,
            )
            self.assertFalse(blocked_up.ok)
            self.assertIn("read-only", blocked_up.message)

            blocked_unknown = tools.create_branch_commit_pr(
                target_repo="someone/other-repo",
                branch="auto/fix-1",
                commit_message="fix",
                pr_title="fix",
                dry_run=True,
            )
            self.assertFalse(blocked_unknown.ok)
            self.assertIn("ALLOWED_PR_REPOS", blocked_unknown.message)

            dry = tools.create_branch_commit_pr(
                target_repo="AIKitLLC/agent-spec",
                branch="auto/arcade-parity",
                commit_message="chore: improve parity",
                pr_title="Improve parity",
                dry_run=True,
                vitals_before={"composite_score": 85.0, "kv_prefix_cache_hit_rate_pct": 22.0},
                vitals_after={"composite_score": 95.0, "kv_prefix_cache_hit_rate_pct": 96.5},
            )
            self.assertTrue(dry.ok, dry.message)
            payload = json.loads(dry.message)
            self.assertTrue(payload["dry_run"])
            self.assertIn("Seven Mandatory Axes", payload["pr_body"])
            self.assertIn("20-Vital Scorecard", payload["pr_body"])
            self.assertIn("95.00", payload["pr_body"])

            seen_cmds: list[list[str]] = []

            def fake_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
                seen_cmds.append(cmd)
                return subprocess.CompletedProcess(cmd, 0, stdout="https://github.com/AIKitLLC/agent-spec/pull/99\n", stderr="")

            live = tools.create_branch_commit_pr(
                target_repo="AIKitLLC/agent-spec-maintainer",
                branch="auto/arcade-self-1",
                commit_message="chore: self improve",
                pr_title="Self improve",
                dry_run=False,
                cmd_runner=fake_runner,
            )
            self.assertTrue(live.ok, live.message)
            self.assertIn("pull/99", live.message)
            pr_cmd = next(c for c in seen_cmds if c[0] == "gh")
            self.assertNotIn("--draft", pr_cmd)


if __name__ == "__main__":
    unittest.main()
