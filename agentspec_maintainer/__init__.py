# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Standalone self-dogfooding maintainer for oracle/agent-spec (fork: AIKitLLC/agent-spec)."""

from .fork_pr_reviewer import (
    ALL_REQUIRED_GATE_IDS,
    EXTENDED_GATE_IDS,
    VITAL_GATE_IDS,
    ForkPrCandidate,
    ForkPrReviewDecision,
    review_fork_pr,
)
from .gates import (
    GATE_PY_TS_PARITY,
    GATE_SECURITY_BANDIT,
    GATE_SERDE,
    evaluate_all_gates,
    run_custom_gate,
)
from .optimizer_agent import (
    AgentSpecCodeOptimizerAgent,
    OptimizationTask,
    OptimizerRunResult,
    distill_lesson,
    is_task_cooled_down,
)
from .osm_mcp_server import OSM_TOOLS, OsmMcpServer
from .spec import (
    build_maintainer_agent_spec,
    canonical_json,
    load_pyagentspec_adapter,
    roundtrip_agent_spec,
    validate_agent_spec_document,
)
from .workspace_tools import CodingWorkspaceTools, DiffStats, ToolResult

__all__ = [
    "ALL_REQUIRED_GATE_IDS",
    "EXTENDED_GATE_IDS",
    "GATE_PY_TS_PARITY",
    "GATE_SECURITY_BANDIT",
    "GATE_SERDE",
    "OSM_TOOLS",
    "VITAL_GATE_IDS",
    "AgentSpecCodeOptimizerAgent",
    "CodingWorkspaceTools",
    "DiffStats",
    "ForkPrCandidate",
    "ForkPrReviewDecision",
    "OptimizationTask",
    "OptimizerRunResult",
    "OsmMcpServer",
    "ToolResult",
    "build_maintainer_agent_spec",
    "canonical_json",
    "distill_lesson",
    "evaluate_all_gates",
    "is_task_cooled_down",
    "load_pyagentspec_adapter",
    "review_fork_pr",
    "roundtrip_agent_spec",
    "run_custom_gate",
    "validate_agent_spec_document",
]
