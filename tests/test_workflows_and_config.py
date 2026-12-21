# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Governance contract tests for maintainer.yaml and SHA-pinned GitHub Actions workflows."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from rul_codegraph_mcp.yaml_lite import load_yaml_file

REPO_ROOT = Path(__file__).resolve().parents[1]
_SHA_USES_RE = re.compile(r"uses:\s+([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)@([0-9a-f]{40})")


class WorkflowsAndConfigTest(unittest.TestCase):
    def test_maintainer_yaml_contract(self) -> None:
        cfg = load_yaml_file(REPO_ROOT / "maintainer.yaml")
        self.assertEqual(cfg["project"], "agent-spec")
        self.assertEqual(cfg["language"], "python")
        self.assertEqual(cfg["lang_tag"], "PY")
        self.assertEqual(cfg["maintainer_repo"], "AIKitLLC/agent-spec-maintainer")
        self.assertEqual(cfg["upstream_repo"], "oracle/agent-spec")
        self.assertEqual(cfg["fork_repo"], "tuannx/agent-spec")
        self.assertIs(cfg["upstream_automation"], False)

        llm = cfg["llm_provider"]
        self.assertEqual(llm["provider"], "meta-model-api")
        self.assertEqual(llm["base_url"], "https://api.meta.ai/v1")
        self.assertEqual(llm["default_model"], "muse-ember-1.1")
        self.assertEqual(llm["model_chain"], ["muse-ember-1.1", "muse-ember-1.0"])
        self.assertIn("META_API_KEY", llm["api_key_envs"])
        self.assertIn("MODEL_API_KEY", llm["api_key_envs"])
        self.assertEqual(llm["max_output_tokens"], 262144)
        self.assertIs(llm["omit_json_object_response_format"], True)

        self.assertEqual(len(cfg["gates"]["vital_required"]), 12)
        self.assertEqual(len(cfg["gates"]["extended_blocking"]), 2)
        self.assertEqual(len(cfg["gates"]["custom_gates"]), 3)

    def test_workflows_are_sha_pinned_and_maintainer_loop_has_no_cron(self) -> None:
        ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        loop_text = (REPO_ROOT / ".github" / "workflows" / "maintainer-loop.yml").read_text(
            encoding="utf-8"
        )
        for text in (ci_text, loop_text):
            uses_lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith(("- uses:", "uses:"))]
            self.assertGreater(len(uses_lines), 0)
            for line in uses_lines:
                self.assertRegex(line, _SHA_USES_RE, f"Action must be SHA-pinned: {line}")

        self.assertIn("workflow_dispatch:", loop_text)
        self.assertNotIn("schedule:", loop_text)
        self.assertNotIn("cron:", loop_text)
        self.assertIn("META_API_KEY", loop_text)
        self.assertIn("MODEL_API_KEY", loop_text)
        self.assertIn("OPENROUTER_API_KEY", loop_text)
        self.assertIn("GEMINI_API_KEY", loop_text)


if __name__ == "__main__":
    unittest.main()
