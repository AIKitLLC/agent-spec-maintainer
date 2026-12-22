# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Declarative Oracle Agent Spec representation of the OSS Maintainer Agent itself."""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from typing import Any

REQUIRED_AGENT_FIELDS = frozenset(
    {
        "component_type",
        "id",
        "name",
        "description",
        "system_prompt",
        "llm_config",
        "tools",
        "inputs",
        "outputs",
        "metadata",
    }
)

REQUIRED_TOOL_NAMES = (
    "rul_graph_blast_radius",
    "rul_graph_lookup",
    "verify_vital_gates",
)


def build_maintainer_agent_spec(generation: int = 0) -> dict[str, Any]:
    """Build the standalone agent-spec-maintainer as a declarative Oracle Agent Spec document."""
    return {
        "agentspec_version": "25.4.1",
        "component_type": "Agent",
        "id": "oss-maintainer-agent-agentspec",
        "name": "OSS Maintainer Agent (Agent Spec Self-Host)",
        "description": (
            "Maintains oracle/agent-spec (AIKitLLC/agent-spec) using rul-codegraph MCP "
            "blast-radius analysis and the 12 Vital Gates."
        ),
        "system_prompt": (
            "Run mandatory Turn-1 rul-codegraph blast radius before proposing edits. "
            "Preserve pyagentspec/tsagentspec schema parity, lossless AgentSpec serde, "
            "and bandit.yaml security invariants. Never push upstream without approval. "
            "Task: {{task_prompt}}"
        ),
        "llm_config": {
            "component_type": "VllmConfig",
            "id": "oss-maintainer-llm-config",
            "name": "deepseek-flash",
            "model_id": "deepseek-flash",
            "url": "https://api.deepseek.com/v1",
        },
        "tools": [
            {
                "component_type": "ServerTool",
                "id": "tool-rul-graph-blast-radius",
                "name": "rul_graph_blast_radius",
                "description": "Compute 2-hop blast radius through rulite-mcp code graph.",
                "inputs": [
                    {"title": "query_text", "type": "string"},
                    {"title": "k", "type": "integer", "default": 5},
                    {"title": "hops", "type": "integer", "default": 2},
                ],
                "outputs": [
                    {"title": "node_count", "type": "integer"},
                    {"title": "seeds", "type": "array"},
                ],
            },
            {
                "component_type": "ServerTool",
                "id": "tool-rul-graph-lookup",
                "name": "rul_graph_lookup",
                "description": "Lookup symbol definitions and edges in rulite-mcp code graph.",
                "inputs": [
                    {"title": "name", "type": "string"},
                    {"title": "exact", "type": "boolean", "default": False},
                ],
                "outputs": [{"title": "nodes", "type": "array"}],
            },
            {
                "component_type": "ServerTool",
                "id": "tool-verify-vital-gates",
                "name": "verify_vital_gates",
                "description": "Evaluate all 12 Vital Gates and blocking custom AgentSpec gates.",
                "inputs": [
                    {"title": "project", "type": "string"},
                    {"title": "generation", "type": "integer"},
                ],
                "outputs": [
                    {"title": "all_passed", "type": "boolean"},
                    {"title": "gate_results", "type": "array"},
                ],
            },
        ],
        "inputs": [{"title": "task_prompt", "type": "string"}],
        "outputs": [{"title": "verification_report", "type": "object"}],
        "metadata": {
            "generation": int(generation),
            "project": "agent-spec",
            "maintainer_repo": "AIKitLLC/agent-spec-maintainer",
            "upstream_repo": "oracle/agent-spec",
            "fork_repo": "AIKitLLC/agent-spec",
        },
    }


def canonical_json(doc: dict[str, Any]) -> str:
    """Serialize an AgentSpec dict deterministically for byte-equivalent checks."""
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def validate_agent_spec_document(doc: dict[str, Any]) -> list[str]:
    """Validate required Oracle Agent Spec fields, template binding, and tool contract."""
    errors: list[str] = []
    if doc.get("component_type") != "Agent":
        errors.append(f"Expected component_type='Agent', got {doc.get('component_type')!r}")
    missing = sorted(REQUIRED_AGENT_FIELDS - set(doc.keys()))
    if missing:
        errors.append(f"Missing Agent fields: {missing}")
    prompt = str(doc.get("system_prompt", ""))
    if "{{task_prompt}}" not in prompt:
        errors.append("system_prompt must bind '{{task_prompt}}'")
    llm_cfg = doc.get("llm_config")
    if not isinstance(llm_cfg, dict) or llm_cfg.get("model_id") != "deepseek-flash":
        errors.append("llm_config.model_id must default to 'deepseek-flash'")
    tools = doc.get("tools")
    if not isinstance(tools, list):
        errors.append("Field 'tools' must be a list")
        return errors
    names = {t.get("name") for t in tools if isinstance(t, dict)}
    for req_name in REQUIRED_TOOL_NAMES:
        if req_name not in names:
            errors.append(f"Missing required AgentSpec tool: {req_name}")
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("component_type") != "ServerTool":
            errors.append(f"Tool must have component_type='ServerTool': {tool!r}")
    return errors


@dataclass(frozen=True)
class PyAgentSpecAdapterInfo:
    """Indicates whether real `pyagentspec` or canonical offline verifier is active."""

    backend: str  # "pyagentspec" | "pyagentspec-offline"
    version: str
    serializer_cls: type[Any] | None = None
    deserializer_cls: type[Any] | None = None


def load_pyagentspec_adapter() -> PyAgentSpecAdapterInfo:
    """Dynamically import real `pyagentspec` serializer/deserializer when installed."""
    try:
        pkg = importlib.import_module("pyagentspec")
        ser_mod = importlib.import_module("pyagentspec.serialization")
        ser_cls = getattr(ser_mod, "AgentSpecSerializer")
        des_cls = getattr(ser_mod, "AgentSpecDeserializer")
        return PyAgentSpecAdapterInfo(
            backend="pyagentspec",
            version=str(getattr(pkg, "__version__", "unknown")),
            serializer_cls=ser_cls,
            deserializer_cls=des_cls,
        )
    except (ImportError, AttributeError):
        return PyAgentSpecAdapterInfo(
            backend="pyagentspec-offline",
            version="0.1.0-offline",
        )


def roundtrip_agent_spec(doc: dict[str, Any]) -> tuple[bool, str, PyAgentSpecAdapterInfo]:
    """Serialize -> deserialize -> serialize an AgentSpec document and verify byte equivalence."""
    adapter = load_pyagentspec_adapter()
    if adapter.backend == "pyagentspec" and adapter.serializer_cls and adapter.deserializer_cls:
        serializer = adapter.serializer_cls()
        deserializer = adapter.deserializer_cls()
        raw_in = canonical_json(doc)
        try:
            obj = deserializer.from_json(raw_in)
            raw_1 = serializer.to_json(obj)
            obj_2 = deserializer.from_json(raw_1)
            raw_2 = serializer.to_json(obj_2)
            norm_1 = canonical_json(json.loads(raw_1))
            norm_2 = canonical_json(json.loads(raw_2))
            if norm_1 != norm_2:
                return False, "pyagentspec serialize->deserialize->serialize mismatch", adapter
            return True, "pyagentspec byte-equivalent roundtrip OK", adapter
        except Exception as exc:
            return False, f"pyagentspec roundtrip error: {exc}", adapter

    raw_1 = canonical_json(doc)
    restored = json.loads(raw_1)
    raw_2 = canonical_json(restored)
    if raw_1 != raw_2:
        return False, "canonical AgentSpec JSON roundtrip mismatch", adapter
    errors = validate_agent_spec_document(restored)
    if errors:
        return False, "; ".join(errors), adapter
    return True, "canonical AgentSpec JSON byte-equivalent roundtrip OK", adapter
