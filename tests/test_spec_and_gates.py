# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Unit tests for declarative AgentSpec roundtrip, py/ts parity, and AST Bandit gate."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agentspec_maintainer.gates import (
    GATE_PY_TS_PARITY,
    GATE_SECURITY_BANDIT,
    GATE_SERDE,
    check_py_ts_schema_parity,
    check_security_bandit,
    check_serde_roundtrip,
    evaluate_all_gates,
)
from agentspec_maintainer.spec import (
    build_maintainer_agent_spec,
    canonical_json,
    roundtrip_agent_spec,
    validate_agent_spec_document,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class SpecAndGatesTest(unittest.TestCase):
    def test_agent_spec_roundtrip_and_deepseek_llm_config(self) -> None:
        doc = build_maintainer_agent_spec(generation=2)
        self.assertEqual(doc["component_type"], "Agent")
        self.assertIn("{{task_prompt}}", doc["system_prompt"])
        self.assertEqual(doc["llm_config"]["name"], "deepseek-flash")
        self.assertEqual(doc["llm_config"]["model_id"], "deepseek-flash")
        self.assertEqual(doc["llm_config"]["url"], "https://api.deepseek.com/v1")
        self.assertEqual(validate_agent_spec_document(doc), [])

        ok, detail, adapter = roundtrip_agent_spec(doc)
        self.assertTrue(ok, detail)
        self.assertIn(adapter.backend, ("pyagentspec", "pyagentspec-offline"))
        self.assertEqual(canonical_json(doc), canonical_json(build_maintainer_agent_spec(generation=2)))

        bad = dict(doc)
        bad["system_prompt"] = "missing template binding"
        self.assertTrue(any("{{task_prompt}}" in e for e in validate_agent_spec_document(bad)))

    def test_py_ts_schema_parity_detects_drift_and_passes_matching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            py_dir = root / "pyagentspec" / "src" / "pyagentspec"
            ts_dir = root / "tsagentspec" / "src"
            py_dir.mkdir(parents=True)
            ts_dir.mkdir(parents=True)
            (py_dir / "agent.py").write_text(
                "class Agent:\n    name: str\n    system_prompt: str\n",
                encoding="utf-8",
            )
            (ts_dir / "agent.ts").write_text(
                "export interface Agent {\n  name: string;\n  systemPrompt: string;\n}\n",
                encoding="utf-8",
            )
            res = check_py_ts_schema_parity(fork_dir=root)
            self.assertEqual(res["id"], GATE_PY_TS_PARITY)
            self.assertTrue(res["passed"], res["detail"])

            # Introduce unexpected field drift in Python only -> gate must FAIL
            (py_dir / "agent.py").write_text(
                "class Agent:\n    name: str\n    system_prompt: str\n    extra_unmirrored: str\n",
                encoding="utf-8",
            )
            drifted = check_py_ts_schema_parity(fork_dir=root)
            self.assertFalse(drifted["passed"])
            self.assertIn("extra_unmirrored", drifted["detail"])

    def test_ast_bandit_gate_catches_banned_patterns_and_passes_this_repo(self) -> None:
        own = check_security_bandit(REPO_ROOT)
        self.assertEqual(own["id"], GATE_SECURITY_BANDIT)
        self.assertTrue(own["passed"], own["detail"])

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.py"
            bad_fn = "ev" + "al"
            bad.write_text(f"x = {bad_fn}('1+1')\n", encoding="utf-8")
            res = check_security_bandit(tmp)
            self.assertFalse(res["passed"])
            self.assertIn("banned call", res["detail"])

        serde = check_serde_roundtrip()
        self.assertEqual(serde["id"], GATE_SERDE)
        self.assertTrue(serde["passed"])

        all_gates = evaluate_all_gates(source_root=REPO_ROOT)
        self.assertEqual(len(all_gates), 3)
        self.assertTrue(all(g["passed"] for g in all_gates))


if __name__ == "__main__":
    unittest.main()
