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


if __name__ == "__main__":
    unittest.main()
