# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Unit tests for AST code graph acyclicity, secret env scrubbing, and self-rebuild rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rul_codegraph_mcp.ast_graph import analyze_python_tree
from rul_codegraph_mcp.client import scrub_environment
from rul_codegraph_mcp.self_rebuild import load_manifest, run_rebuild_and_rerun

REPO_ROOT = Path(__file__).resolve().parents[1]


class CodegraphAndRebuildTest(unittest.TestCase):
    def test_own_repo_has_zero_runtime_cycles(self) -> None:
        graph = analyze_python_tree(REPO_ROOT, include_tests=False)
        self.assertEqual(graph.parse_errors, [])
        self.assertEqual(graph.runtime_cycles(), [])
        self.assertGreater(graph.node_count, 10)

    def test_scrub_environment_strips_secret_keys(self) -> None:
        sample = {
            "PATH": "/usr/bin",
            "DEEPSEEK_API_KEY": "redacted-placeholder",
            "OPENROUTER_API_KEY": "redacted-placeholder",
            "GITHUB_TOKEN": "redacted-placeholder",
            "DATABASE_URL": "postgres://example.invalid/db",
            "SAFE_FLAG": "1",
        }
        cleaned = scrub_environment(sample)
        self.assertEqual(set(cleaned.keys()), {"PATH", "SAFE_FLAG"})

    def test_self_rebuild_advances_generation_and_rolls_back_on_gate_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "agentspec_maintainer"
            src.mkdir()
            (src / "a.py").write_text("v = 1\n", encoding="utf-8")
            manifest_path = root / "runtime-manifest.json"

            # First build: gen 0 -> gen 1
            res1 = run_rebuild_and_rerun(
                project="agent-spec",
                runtime_name="pyagentspec",
                manifest_path=manifest_path,
                fork_dir=root,
                watched_paths=["agentspec_maintainer"],
                fallback_source_root=root,
                build_fn=None,
                rerun_fn=lambda gen: (True, f"gen {gen} ok"),
                rollback_on_gate_failure=True,
            )
            self.assertTrue(res1.rebuilt)
            self.assertFalse(res1.rolled_back)
            self.assertEqual(res1.generation_before, 0)
            self.assertEqual(res1.generation_after, 1)

            # Mutate watched file and fail rerun -> must roll back to gen 1
            (src / "a.py").write_text("v = 2\n", encoding="utf-8")
            res2 = run_rebuild_and_rerun(
                project="agent-spec",
                runtime_name="pyagentspec",
                manifest_path=manifest_path,
                fork_dir=root,
                watched_paths=["agentspec_maintainer"],
                fallback_source_root=root,
                build_fn=None,
                rerun_fn=lambda _gen: (False, "simulated gate regression"),
                rollback_on_gate_failure=True,
            )
            self.assertTrue(res2.rebuilt)
            self.assertTrue(res2.rolled_back)
            self.assertEqual(res2.status, "rolled-back")
            self.assertEqual(res2.generation_after, 1)
            reloaded = load_manifest(manifest_path, project="agent-spec", runtime_name="pyagentspec")
            self.assertEqual(reloaded["generation"], 1)


if __name__ == "__main__":
    unittest.main()
