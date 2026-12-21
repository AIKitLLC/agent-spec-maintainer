# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Unit tests for 20-Vital scorecard, 40-turn KV-prefix cache >=95% simulation, and CI ratchet."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from agentspec_maintainer.optimizer_agent import AgentSpecCodeOptimizerAgent, OptimizationTask
from agentspec_maintainer.vitals_ratchet import (
    AXES,
    LEVELS,
    VITAL_DEFINITIONS,
    evaluate_current_scorecard,
    evaluate_ratchet,
    render_markdown_table,
    simulate_prefix_cache_hit_rate,
)
from agentspec_maintainer.workspace_tools import CodingWorkspaceTools
from rul_codegraph_mcp.deepseek_llm import ReadFileCacheDeduplicator, format_turn_cursor

REPO_ROOT = Path(__file__).resolve().parents[1]


class VitalsRatchetTest(unittest.TestCase):
    def test_weights_sum_to_one_and_saved_vitals_files_are_complete(self) -> None:
        self.assertEqual(len(VITAL_DEFINITIONS), 20)
        self.assertAlmostEqual(sum(d[4] for d in VITAL_DEFINITIONS), 1.0, places=6)
        self.assertAlmostEqual(sum(a[2] for a in AXES), 1.0, places=6)
        self.assertAlmostEqual(sum(lv[2] for lv in LEVELS), 1.0, places=6)

        for fname in ("vitals-baseline.json", "vitals.json"):
            doc = json.loads((REPO_ROOT / "triage-state" / fname).read_text(encoding="utf-8"))
            self.assertEqual(doc["schema_version"], "1.0")
            self.assertEqual(len(doc["vitals"]), 20)
            self.assertEqual(len(doc["axis_scores"]), 7)
            self.assertEqual(len(doc["level_scores"]), 4)
            self.assertAlmostEqual(sum(a["weight"] for a in doc["axis_scores"]), 1.0, places=6)
            self.assertAlmostEqual(sum(lv["weight"] for lv in doc["level_scores"]), 1.0, places=6)
            self.assertEqual([v["id"] for v in doc["vitals"]], [f"V{i:02d}" for i in range(1, 21)])

    def test_40_turn_kv_prefix_cache_simulation_exceeds_95_percent(self) -> None:
        sim_opt = simulate_prefix_cache_hit_rate(40, deduplicate_reads=True)
        sim_raw = simulate_prefix_cache_hit_rate(40, deduplicate_reads=False)

        self.assertGreaterEqual(sim_opt.hit_rate_pct, 95.0)
        self.assertEqual(sim_opt.routing_key, "osm-agent-spec")
        self.assertGreater(sim_opt.dedup_hits, 0)
        self.assertGreater(sim_opt.dedup_saved_chars, 0)
        self.assertLess(sim_opt.miss_chars, sim_raw.miss_chars)
        self.assertLess(sim_opt.total_prompt_chars, sim_raw.total_prompt_chars)

    def test_optimizer_deduplicates_unchanged_reads_and_invalidates_on_edit(self) -> None:
        dedup = ReadFileCacheDeduplicator()
        first = dedup.process_read("a.py", "print(1)\n" * 50, turn=1)
        self.assertIn("print(1)", first)
        second = dedup.process_read("a.py", "print(1)\n" * 50, turn=2)
        self.assertEqual(second, "[cache-ref: a.py unchanged since Turn 1]")
        dedup.invalidate("a.py")
        third = dedup.process_read("a.py", "print(1)\n" * 50, turn=3)
        self.assertIn("print(1)", third)

        self.assertEqual(
            format_turn_cursor(turn=2, max_turns=40, edits_applied=1, max_files=15),
            "Turn 2/40 | edits=1/15",
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "sample.py"
            target.write_text("VALUE = 1\n" * 40, encoding="utf-8")
            ws = CodingWorkspaceTools(workspace_root=root)
            seen_prompts: list[list[dict[str, str]]] = []
            replies = iter(
                [
                    '{"action":"tools","calls":[{"name":"graph_blast_radius","args":{"query":"VALUE"}},{"name":"read_file","args":{"path":"sample.py"}}]}',
                    '{"action":"tools","calls":[{"name":"read_file","args":{"path":"sample.py"}}]}',
                    '{"action":"finish","succeeded":true,"summary":"dedup checked"}',
                ]
            )

            def fake_llm(msgs: list[dict[str, str]]) -> str:
                seen_prompts.append(copy.deepcopy(msgs))
                return next(replies)

            agent = AgentSpecCodeOptimizerAgent(
                workspace=ws,
                llm_call=fake_llm,
                codegraph_call=lambda _n, _a: {"nodes": 1},
                max_turns=5,
            )
            res = agent.run(OptimizationTask("t1", "sample", "check dedup", "VALUE"))
            self.assertTrue(res.succeeded)
            # Static prefix messages[0] and messages[1] stay byte-identical on every turn
            self.assertEqual(seen_prompts[0][0], seen_prompts[2][0])
            self.assertEqual(seen_prompts[0][1], seen_prompts[2][1])
            self.assertIn("Turn 1/5", seen_prompts[0][-1]["content"])
            self.assertIn("[cache-ref: sample.py unchanged since Turn 1]", json.dumps(seen_prompts[2]))

    def test_ratchet_enforces_95_cache_floor_and_no_regression(self) -> None:
        baseline = json.loads((REPO_ROOT / "triage-state" / "vitals-baseline.json").read_text(encoding="utf-8"))
        cand, sim = evaluate_current_scorecard(ci_cache_rate=100.0, turns=40)
        ok_verdict = evaluate_ratchet(baseline, cand, min_cache_rate=95.0, enforce_ci_cache=True)
        self.assertTrue(ok_verdict["passed"], ok_verdict["violations"])
        self.assertIn("## 20-Vital Multi-Level Scorecard", render_markdown_table(cand, ok_verdict, sim))

        low_v05 = copy.deepcopy(cand)
        for v in low_v05["vitals"]:
            if v["id"] == "V05":
                v["score"] = 91.2
        fail_v05 = evaluate_ratchet(baseline, low_v05, min_cache_rate=95.0, enforce_ci_cache=True)
        self.assertFalse(fail_v05["passed"])
        self.assertTrue(any("V05" in msg for msg in fail_v05["violations"]))

        low_v12 = copy.deepcopy(cand)
        for v in low_v12["vitals"]:
            if v["id"] == "V12":
                v["score"] = 50.0
        fail_v12 = evaluate_ratchet(baseline, low_v12, min_cache_rate=95.0, enforce_ci_cache=True)
        self.assertFalse(fail_v12["passed"])
        self.assertTrue(any("V12" in msg for msg in fail_v12["violations"]))

        regressed = copy.deepcopy(cand)
        regressed["composite_score"] = baseline["composite_score"] - 0.5
        fail_comp = evaluate_ratchet(baseline, regressed, min_cache_rate=95.0, enforce_ci_cache=True)
        self.assertFalse(fail_comp["passed"])

        sec_drop = copy.deepcopy(cand)
        for v in sec_drop["vitals"]:
            if v["id"] == "V17":
                v["score"] = 90.0
        fail_sec = evaluate_ratchet(baseline, sec_drop, min_cache_rate=95.0, enforce_ci_cache=True)
        self.assertFalse(fail_sec["passed"])
        self.assertTrue(any("V17" in msg for msg in fail_sec["violations"]))


if __name__ == "__main__":
    unittest.main()
