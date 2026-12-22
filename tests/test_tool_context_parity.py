# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Deterministic tool-schema, prompt-context, dispatcher, and stale-ref parity tests."""

from __future__ import annotations

import ast
import json
import re
import unittest
from pathlib import Path

from agentspec_maintainer.__main__ import _build_offline_diagnosis_llm
from agentspec_maintainer.optimizer_agent import (
    CODEGRAPH_TOOLS,
    PROMPT_TOOL_SCHEMAS,
    STATIC_SYSTEM_PROMPT,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _extract_dispatcher_tools_and_args(path: Path) -> dict[str, set[str]]:
    """Parse `CodingWorkspaceTools.dispatch()` via AST and extract tool names + args.get keys."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    dispatch_fn: ast.FunctionDef | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "dispatch":
            dispatch_fn = node
            break
    assert dispatch_fn is not None, "CodingWorkspaceTools.dispatch not found"

    result: dict[str, set[str]] = {}
    for stmt in dispatch_fn.body:
        if (
            isinstance(stmt, ast.If)
            and isinstance(stmt.test, ast.Compare)
            and isinstance(stmt.test.left, ast.Name)
            and stmt.test.left.id == "name"
            and len(stmt.test.ops) == 1
            and isinstance(stmt.test.ops[0], ast.Eq)
            and len(stmt.test.comparators) == 1
            and isinstance(stmt.test.comparators[0], ast.Constant)
            and isinstance(stmt.test.comparators[0].value, str)
        ):
            tool_name = stmt.test.comparators[0].value
            keys: set[str] = set()
            for sub in ast.walk(ast.Module(body=stmt.body, type_ignores=[])):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "get"
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id == "args"
                    and sub.args
                    and isinstance(sub.args[0], ast.Constant)
                    and isinstance(sub.args[0].value, str)
                ):
                    keys.add(sub.args[0].value)
            result[tool_name] = keys
    return result


class ToolAndContextParityTest(unittest.TestCase):
    def test_prompt_schemas_match_dispatcher_and_codegraph_1_to_1(self) -> None:
        ws_tools = _extract_dispatcher_tools_and_args(
            REPO_ROOT / "agentspec_maintainer" / "workspace_tools.py"
        )
        expected_tools = set(ws_tools) | set(CODEGRAPH_TOOLS) | {"finish"}
        self.assertEqual(set(PROMPT_TOOL_SCHEMAS), expected_tools)

        # Verify every workspace tool argument key matches dispatch() 1:1.
        for tool_name, actual_keys in ws_tools.items():
            documented_keys = set(PROMPT_TOOL_SCHEMAS[tool_name])
            self.assertEqual(
                documented_keys,
                actual_keys,
                f"Arg mismatch for tool {tool_name!r}: prompt={documented_keys} dispatch={actual_keys}",
            )

        # Verify every tool signature appears verbatim in STATIC_SYSTEM_PROMPT.
        for tool_name, keys in PROMPT_TOOL_SCHEMAS.items():
            expected_sig = f"- {tool_name}({', '.join(keys)})" if keys else f"- {tool_name}()"
            self.assertIn(expected_sig, STATIC_SYSTEM_PROMPT)

    def test_static_system_prompt_context_and_immutability(self) -> None:
        for required in (
            "oracle/agent-spec",
            "READ-ONLY",
            "upstream_automation: false",
            "AIKitLLC/agent-spec",
            "AIKitLLC/agent-spec-maintainer",
            "pytest -q",
            "ruff check",
            "compileall",
            "graph_blast_radius",
            "Stagnation early-stop",
            "rotate",
            "[cache-ref:",
        ):
            self.assertIn(required, STATIC_SYSTEM_PROMPT)

        # Must contain zero dynamic timestamps or UUIDs (preserves V05 >= 95% KV cache).
        self.assertIsNone(re.search(r"\b20\d{2}-\d{2}-\d{2}T\d{2}:\d{2}", STATIC_SYSTEM_PROMPT))
        self.assertIsNone(
            re.search(
                r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
                STATIC_SYSTEM_PROMPT,
            )
        )

    def test_zero_stale_llm_or_fork_references_in_repo(self) -> None:
        banned = (
            "muse-" + "ember",
            "META_" + "API_KEY",
            "MODEL_" + "API_KEY",
            "tuannx/" + "agent-spec",
        )
        # Check exact repo slug boundary for retired personal fork slugs.
        stale_fork_re = re.compile(r"tuannx/" + r"agents(?![A-Za-z0-9_-])")
        for path in sorted(REPO_ROOT.rglob("*")):
            if not path.is_file() or ".git" in path.parts or "__pycache__" in path.parts:
                continue
            if path.suffix.lower() not in {".py", ".yaml", ".yml", ".md", ".json", ".toml", ".sh"}:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for token in banned:
                self.assertNotIn(token, text, f"Stale token {token!r} in {path}")
            self.assertIsNone(stale_fork_re.search(text), f"Stale fork slug in {path}")

    def test_offline_diagnosis_distinguishes_dry_run_from_missing_key(self) -> None:
        dry_with_key = _build_offline_diagnosis_llm("dogfood-self", dry_run=True, api_key_configured=True)
        _ = dry_with_key([])
        finish_dry = json.loads(dry_with_key([]))
        self.assertIn("dry_run=True", finish_dry["summary"])
        self.assertNotIn("not configured", finish_dry["summary"])

        missing_key = _build_offline_diagnosis_llm("dogfood-self", dry_run=False, api_key_configured=False)
        _ = missing_key([])
        finish_missing = json.loads(missing_key([]))
        self.assertIn("DEEPSEEK_API_KEY not configured", finish_missing["summary"])


if __name__ == "__main__":
    unittest.main()
