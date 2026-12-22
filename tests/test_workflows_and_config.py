# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Governance contract tests for maintainer.yaml and SHA-pinned GitHub Actions workflows."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from rul_codegraph_mcp.yaml_lite import load_yaml_file

REPO_ROOT = Path(__file__).resolve().parents[1]
_SHA_USES_RE = re.compile(r"uses:\s+([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*)@([0-9a-f]{40})")


class WorkflowsAndConfigTest(unittest.TestCase):
    def test_maintainer_yaml_contract(self) -> None:
        cfg = load_yaml_file(REPO_ROOT / "maintainer.yaml")
        self.assertEqual(cfg["project"], "agent-spec")
        self.assertEqual(cfg["language"], "python")
        self.assertEqual(cfg["lang_tag"], "PY")
        self.assertEqual(cfg["maintainer_repo"], "AIKitLLC/agent-spec-maintainer")
        self.assertEqual(cfg["upstream_repo"], "oracle/agent-spec")
        self.assertEqual(cfg["fork_repo"], "AIKitLLC/agent-spec")
        self.assertIs(cfg["upstream_automation"], False)

        llm = cfg["llm_provider"]
        self.assertEqual(llm["provider"], "deepseek")
        self.assertEqual(llm["base_url"], "https://api.deepseek.com/v1")
        self.assertEqual(llm["default_model"], "deepseek-flash")
        self.assertEqual(llm["model_chain"], ["deepseek-flash"])
        self.assertEqual(llm["api_key_envs"], ["DEEPSEEK_API_KEY"])
        self.assertEqual(llm["models_env"], "OSM_DEEPSEEK_MODELS")
        self.assertEqual(llm["max_output_tokens"], 262144)
        self.assertIs(llm["omit_json_object_response_format"], True)

        self.assertEqual(len(cfg["gates"]["vital_required"]), 12)
        self.assertEqual(len(cfg["gates"]["extended_blocking"]), 2)
        self.assertEqual(len(cfg["gates"]["custom_gates"]), 3)

    def test_all_four_workflows_are_sha_pinned_and_maintainer_loop_has_six_modes_no_cron(self) -> None:
        wf_dir = REPO_ROOT / ".github" / "workflows"
        expected_files = (
            "ci.yml",
            "arcade-agent-analysis.yml",
            "redteam-doctrine.yml",
            "maintainer-loop.yml",
        )
        for fname in expected_files:
            text = (wf_dir / fname).read_text(encoding="utf-8")
            uses_lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith(("- uses:", "uses:"))]
            self.assertGreater(len(uses_lines), 0, fname)
            for line in uses_lines:
                self.assertRegex(line, _SHA_USES_RE, f"{fname} action must be SHA-pinned: {line}")

        arcade_text = (wf_dir / "arcade-agent-analysis.yml").read_text(encoding="utf-8")
        self.assertIn('languages: "python"', arcade_text)
        self.assertIn('repo-name: "agent-spec-maintainer"', arcade_text)
        self.assertIn("Arcade Architecture Analysis (Python)", arcade_text)
        self.assertIn("2d26423c085b1e9e7cc678bdbc393c31a64b6240", arcade_text)

        loop_text = (wf_dir / "maintainer-loop.yml").read_text(encoding="utf-8")
        self.assertIn("workflow_dispatch:", loop_text)
        self.assertNotIn("schedule:", loop_text)
        self.assertNotIn("cron:", loop_text)
        for mode in (
            "selfcheck",
            "sync-fork",
            "arcade-improve",
            "bug-fix",
            "bug-fix-scaffold",
            "dogfood-self",
            "self-rebuild-rerun",
            "speed-loop",
        ):
            self.assertIn(f"- {mode}", loop_text)
        self.assertIn("agentspec_maintainer.vitals_ratchet", loop_text)
        self.assertIn("DEEPSEEK_API_KEY", loop_text)
        self.assertIn("OPENROUTER_API_KEY", loop_text)
        self.assertIn("GEMINI_API_KEY", loop_text)
        self.assertIn("OSM_GITHUB_APP_ID", loop_text)
        self.assertIn("OSM_GITHUB_APP_INSTALLATION_ID", loop_text)
        self.assertIn("OSM_GITHUB_APP_PRIVATE_KEY", loop_text)
        self.assertNotIn("META_" + "API_KEY", loop_text)
        self.assertNotIn("MODEL_" + "API_KEY", loop_text)
        self.assertNotIn("muse-" + "ember", loop_text)
        self.assertIn("out/", loop_text)
        self.assertIn("GITHUB_STEP_SUMMARY", loop_text)

        pr_tpl = (REPO_ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md").read_text(encoding="utf-8")
        self.assertIn("20-Vital Scorecard", pr_tpl)
        self.assertIn("V05", pr_tpl)
        self.assertIn("V12", pr_tpl)
        # Ensure zero unsafe ${{ inputs.* }} interpolation inside run: lines
        in_run = False
        run_indent = 0
        for line in loop_text.splitlines():
            stripped = line.lstrip(" ")
            indent = len(line) - len(stripped)
            if stripped.startswith("run:"):
                in_run = True
                run_indent = indent
                self.assertNotIn("${{ inputs.", stripped)
                continue
            if in_run:
                if stripped and indent <= run_indent:
                    in_run = False
                else:
                    self.assertNotIn("${{ inputs.", stripped)


if __name__ == "__main__":
    unittest.main()
