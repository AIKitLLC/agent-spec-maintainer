# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Inbound stdio JSON-RPC 2.0 MCP server exposing the 6 canonical `osm.*` tools."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from rul_codegraph_mcp.self_rebuild import detect_drift, load_manifest, run_rebuild_and_rerun
from rul_codegraph_mcp.yaml_lite import load_yaml_file

from .gates import evaluate_all_gates

PROTOCOL_VERSION = "2024-11-05"

OSM_TOOLS: list[dict[str, Any]] = [
    {
        "name": "osm.list_pairs",
        "description": "List the registered project pair managed by agent-spec-maintainer.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "osm.detect_drift",
        "description": "Detect HEAD SHA or watched source tree drift against runtime-manifest.json.",
        "inputSchema": {
            "type": "object",
            "properties": {"fork_dir": {"type": "string"}},
        },
    },
    {
        "name": "osm.run_dogfood_selfcheck",
        "description": "Run AgentSpec serde, py/ts schema parity, and AST Bandit security gates.",
        "inputSchema": {
            "type": "object",
            "properties": {"fork_dir": {"type": "string"}},
        },
    },
    {
        "name": "osm.self_rebuild_rerun",
        "description": "Run drift detect -> rebuild (gen N -> N+1) -> rerun -> rollback-on-failure.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "fork_dir": {"type": "string"},
                "manifest_path": {"type": "string"},
            },
        },
    },
    {
        "name": "osm.cross_compare",
        "description": "Compare pyagentspec <-> tsagentspec core component schemas.",
        "inputSchema": {
            "type": "object",
            "properties": {"fork_dir": {"type": "string"}},
        },
    },
    {
        "name": "osm.query_lessons",
        "description": "Query distilled lessons from triage-state/lessons.json.",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
        },
    },
]


class OsmMcpServer:
    """Stdlib stdio MCP server exposing the 6 `osm.*` tools for AI Kit Studio."""

    def __init__(self, repo_root: str | Path | None = None) -> None:
        self.repo_root = (
            Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[1]
        )

    def _config(self) -> dict[str, Any]:
        cfg_path = self.repo_root / "maintainer.yaml"
        return load_yaml_file(cfg_path) if cfg_path.is_file() else {}

    def _manifest_path(self, override: str | None = None) -> Path:
        if override:
            return Path(override)
        return self.repo_root / "triage-state" / "runtime-manifest.json"

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments or {}
        cfg = self._config()
        fork_dir = args.get("fork_dir") or None

        if name == "osm.list_pairs":
            return {
                "pairs": [
                    {
                        "id": cfg.get("project", "agent-spec"),
                        "language": cfg.get("language", "python"),
                        "lang_tag": cfg.get("lang_tag", "PY"),
                        "maintainer_repo": cfg.get("maintainer_repo", "AIKitLLC/agent-spec-maintainer"),
                        "upstream_repo": cfg.get("upstream_repo", "oracle/agent-spec"),
                        "fork_repo": cfg.get("fork_repo", "AIKitLLC/agent-spec"),
                        "upstream_automation": False,
                    }
                ]
            }

        if name == "osm.detect_drift":
            manifest = load_manifest(
                self._manifest_path(), project="agent-spec", runtime_name="pyagentspec"
            )
            watched = ((cfg.get("dogfood") or {}).get("drift_detection") or {}).get(
                "watched_paths"
            ) or ["agentspec_maintainer"]
            report = detect_drift(
                project="agent-spec",
                runtime_name="pyagentspec",
                manifest=manifest,
                fork_dir=fork_dir,
                watched_paths=watched if fork_dir else ["agentspec_maintainer"],
                fallback_source_root=self.repo_root,
            )
            return {
                "project": report.project,
                "generation": report.manifest_generation,
                "drift_detected": report.drift_detected,
                "sha_changed": report.sha_changed,
                "tree_hash_changed": report.tree_hash_changed,
                "reason": report.reason,
            }

        if name == "osm.run_dogfood_selfcheck":
            source_root = (
                Path(fork_dir) / "pyagentspec" / "src"
                if fork_dir and (Path(fork_dir) / "pyagentspec" / "src").is_dir()
                else self.repo_root
            )
            gates = evaluate_all_gates(source_root=source_root, fork_dir=fork_dir)
            return {
                "project": "agent-spec",
                "custom_gates": gates,
                "all_passed": all(g["passed"] for g in gates),
            }

        if name == "osm.self_rebuild_rerun":
            manifest_path = self._manifest_path(args.get("manifest_path"))

            def _rerun(gen: int) -> tuple[bool, str]:
                gates = evaluate_all_gates(
                    source_root=self.repo_root, fork_dir=fork_dir, generation=gen
                )
                ok = all(g["passed"] for g in gates)
                return ok, "all agent-spec gates passed" if ok else "gate failure"

            result = run_rebuild_and_rerun(
                project="agent-spec",
                runtime_name="pyagentspec",
                manifest_path=manifest_path,
                fork_dir=fork_dir,
                watched_paths=["pyagentspec/src", "tsagentspec/src"] if fork_dir else ["agentspec_maintainer"],
                fallback_source_root=self.repo_root,
                build_fn=None,
                rerun_fn=_rerun,
                rollback_on_gate_failure=True,
            )
            return result.to_dict()

        if name == "osm.cross_compare":
            parity = [
                g
                for g in evaluate_all_gates(source_root=self.repo_root, fork_dir=fork_dir)
                if g["id"] == "GATE-CUSTOM-AGENTSPEC-PY-TS-SCHEMA-PARITY"
            ][0]
            return {"project": "agent-spec", "comparison": parity}

        if name == "osm.query_lessons":
            lessons_path = self.repo_root / "triage-state" / "lessons.json"
            if not lessons_path.is_file():
                return {"project": "agent-spec", "lessons": []}
            doc = json.loads(lessons_path.read_text(encoding="utf-8"))
            lessons = doc.get("lessons") or []
            query = str(args.get("query", "")).strip().lower()
            if query:
                lessons = [
                    item
                    for item in lessons
                    if query in json.dumps(item).lower()
                ]
            return {"project": "agent-spec", "lessons": lessons}

        raise ValueError(f"Unknown osm MCP tool: {name!r}")

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Handle a single JSON-RPC 2.0 message; returns `None` for notifications."""
        req_id = request.get("id")
        method = request.get("method", "")
        params = request.get("params") or {}

        if method.startswith("notifications/"):
            return None
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "agent-spec-maintainer-mcp", "version": "0.1.0"},
                },
            }
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": OSM_TOOLS}}
        if method == "tools/call":
            try:
                output = self.call_tool(str(params.get("name", "")), params.get("arguments") or {})
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(output)}],
                        "structuredContent": output,
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": str(exc)}],
                        "isError": True,
                    },
                }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def main() -> int:
    server = OsmMcpServer()
    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        try:
            req = json.loads(text)
        except json.JSONDecodeError as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
            continue
        resp = server.handle_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
