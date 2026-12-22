# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Unit tests for optimizer Turn-1 guard, cooldown, lessons, and fork-only PR reviewer."""

from __future__ import annotations

import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

from agentspec_maintainer.fork_pr_reviewer import (
    ALL_REQUIRED_GATE_IDS,
    ForkPrCandidate,
    review_fork_pr,
)
from agentspec_maintainer.optimizer_agent import (
    AgentSpecCodeOptimizerAgent,
    OptimizationTask,
    distill_lesson,
    is_task_cooled_down,
)
from agentspec_maintainer.workspace_tools import CodingWorkspaceTools


class OptimizerAndReviewerTest(unittest.TestCase):
    def test_optimizer_enforces_turn1_blast_radius_before_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = CodingWorkspaceTools(tmp, allowed_prefix="pkg")
            replies = iter(
                [
                    json.dumps(
                        {
                            "action": "tools",
                            "calls": [
                                {"name": "create_file", "args": {"path": "pkg/early.py", "content": "x=1\n"}},
                                {"name": "graph_blast_radius", "args": {"query_text": "AgentSpec"}},
                            ],
                        }
                    ),
                    json.dumps(
                        {
                            "action": "tools",
                            "calls": [
                                {"name": "create_file", "args": {"path": "pkg/ok.py", "content": "x = 1\n"}},
                            ],
                        }
                    ),
                    json.dumps({"action": "finish", "succeeded": True, "summary": "ok"}),
                ]
            )
            cg_calls: list[str] = []
            agent = AgentSpecCodeOptimizerAgent(
                workspace=ws,
                llm_call=lambda _msgs: next(replies),
                codegraph_call=lambda name, _args: (cg_calls.append(name) or {"node_count": 3}),
            )
            res = agent.run(OptimizationTask("t1", "pkg", "refactor", "AgentSpec"))
            self.assertTrue(res.succeeded)
            self.assertTrue(res.codegraph_called_turn1)
            self.assertEqual(cg_calls, ["graph_blast_radius"])
            self.assertFalse((Path(tmp) / "pkg" / "early.py").exists())
            self.assertTrue((Path(tmp) / "pkg" / "ok.py").exists())
            self.assertIsNotNone(res.lesson)

    def test_cooldown_and_lesson_dedup(self) -> None:
        now = dt.datetime(2026, 12, 21, 12, 0, tzinfo=dt.timezone.utc)
        metrics = [
            {"module": "pyagentspec.serialization", "base_sha": "abc", "outcome": "FAILED", "timestamp": "2026-12-21T10:00:00Z"},
            {"module": "pyagentspec.serialization", "base_sha": "abc", "outcome": "FAILED", "timestamp": "2026-12-21T11:00:00Z"},
        ]
        self.assertTrue(is_task_cooled_down(metrics, module="pyagentspec.serialization", current_base_sha="abc", now=now))
        self.assertFalse(is_task_cooled_down(metrics, module="pyagentspec.serialization", current_base_sha="def", now=now))

        task = OptimizationTask("t-dedup", "pkg", "test", "q")
        l1 = distill_lesson(task=task, succeeded=True, reason="clean fix", now=now)
        l2 = distill_lesson(task=task, succeeded=True, reason="clean fix", existing_lessons=[l1], now=now)
        self.assertEqual(l2["applied_count"], 2)
        self.assertEqual(l2["success_count"], 2)

    def test_fork_pr_reviewer_blocks_upstream_and_missing_gates_approves_green_fork(self) -> None:
        all_green = {gid: True for gid in ALL_REQUIRED_GATE_IDS}
        ok = ForkPrCandidate(
            repo="AIKitLLC/agent-spec",
            pr_number=12,
            head_ref="auto/arcade-parity-1",
            head_sha="abcdef1234567890",
            changed_files=4,
            changed_lines=120,
            gate_results=all_green,
            all_ci_checks_green=True,
        )
        decision = review_fork_pr(ok)
        self.assertTrue(decision.eligible_to_merge)
        self.assertEqual(decision.marker, "<!-- osm-pr-audit:abcdef123456:APPROVED -->")

        upstream = ForkPrCandidate(**{**ok.__dict__, "repo": "oracle/agent-spec"})
        up_dec = review_fork_pr(upstream)
        self.assertFalse(up_dec.eligible_to_merge)
        self.assertEqual(up_dec.status, "BLOCKED")

        missing_gate = ForkPrCandidate(
            **{**ok.__dict__, "gate_results": {k: v for k, v in all_green.items() if k != "GATE-RUL-CODEGRAPH"}}
        )
        self.assertFalse(review_fork_pr(missing_gate).eligible_to_merge)

    def test_stagnation_early_stop_and_target_rotation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = CodingWorkspaceTools(tmp, allowed_prefix="pkg")
            call_count = {"n": 0}

            def fake_llm(_msgs: list[dict[str, str]]) -> str:
                call_count["n"] += 1
                # First task hits 3 consecutive invalid JSON turns -> stagnates early
                if call_count["n"] <= 3:
                    return "not-json"
                # Second task succeeds cleanly
                return json.dumps({"action": "finish", "succeeded": True, "summary": "rotated ok"})

            agent = AgentSpecCodeOptimizerAgent(
                workspace=ws,
                llm_call=fake_llm,
                max_turns=10,
                max_stagnant_attempts=3,
            )
            now = dt.datetime.now(dt.timezone.utc)
            metrics = [
                {"module": "pkg/cooled", "base_sha": "sha1", "outcome": "FAILED", "timestamp": now.strftime("%Y-%m-%dT%H:%M:%SZ")},
                {"module": "pkg/cooled", "base_sha": "sha1", "outcome": "FAILED", "timestamp": now.strftime("%Y-%m-%dT%H:%M:%SZ")},
            ]
            tasks = [
                OptimizationTask("t-cooled", "pkg/cooled", "skip me", "q"),
                OptimizationTask("t-stuck", "pkg/stuck", "will stagnate", "q"),
                OptimizationTask("t-win", "pkg/win", "succeeds after rotation", "q"),
            ]
            report = agent.run_with_rotation(
                tasks,
                mode="dogfood-self",
                metrics_history=metrics,
                current_base_sha="sha1",
            )
            self.assertEqual(report.skipped_cooled_down, ["t-cooled"])
            self.assertEqual(report.winning_task_id, "t-win")
            self.assertEqual(report.deliverable_kind, "pr_ready")
            self.assertTrue(report.attempted_tasks[0].stagnated)
            self.assertEqual(report.attempted_tasks[0].turns_used, 3)
            self.assertTrue(report.attempted_tasks[1].succeeded)

    def test_dogfood_self_cli_produces_structured_deliverable(self) -> None:
        from agentspec_maintainer.__main__ import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "self.json"
            out_md = Path(tmp) / "self.md"
            rc = cli_main(
                [
                    "--mode",
                    "dogfood-self",
                    "--dry-run",
                    "--output-json",
                    str(out_json),
                    "--output-md",
                    str(out_md),
                ]
            )
            self.assertEqual(rc, 0)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["mode"], "dogfood-self")
            self.assertEqual(data["target_repo"], "AIKitLLC/agent-spec-maintainer")
            self.assertTrue(data["all_passed"])
            self.assertGreaterEqual(data["vitals_v05_cache_pct"], 95.0)
            self.assertIn("dogfood-self", out_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
