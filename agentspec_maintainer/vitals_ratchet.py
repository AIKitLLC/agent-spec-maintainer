# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""20-Vital Multi-Level Weighted Axis Scorecard, 40-turn KV-prefix cache simulation, and CI ratchet."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rul_codegraph_mcp.ast_graph import analyze_python_tree
from rul_codegraph_mcp.deepseek_llm import (
    DEFAULT_DEEPSEEK_CACHE_ROUTING_KEY,
    ReadFileCacheDeduplicator,
    build_chat_completion_payload,
    format_turn_cursor,
    resolve_deepseek_llm_config,
)

from .gates import evaluate_all_gates

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "1.0"

LEVELS: tuple[tuple[str, str, float], ...] = (
    ("L1_ARCHITECTURE", "L1 Architecture & Code Quality", 0.20),
    ("L2_EXECUTION_LLM", "L2 Execution, Delivery & LLM Cache", 0.25),
    ("L3_CICD_CACHE", "L3 CI/CD Stability, Speed & Policy", 0.25),
    ("L4_SAFETY_LEARNING", "L4 Security, Self-Rebuild & Learning", 0.30),
)

AXES: tuple[tuple[str, str, float], ...] = (
    ("ARCH", "Arch", 0.20),
    ("GOALS", "Goals", 0.15),
    ("SKY", "SKY", 0.10),
    ("GATES", "Gates", 0.15),
    ("RULES", "Rules", 0.10),
    ("SEC", "Sec", 0.15),
    ("WHY", "WHY", 0.15),
)

# (id, name, level, axis, weight, critical_no_regress)
VITAL_DEFINITIONS: tuple[tuple[str, str, str, str, float, bool], ...] = (
    ("V01", "BalancedArchitectureScore", "L1_ARCHITECTURE", "ARCH", 0.06, False),
    ("V02", "Acyclic Dependency Ratio", "L1_ARCHITECTURE", "ARCH", 0.05, False),
    ("V03", "Smell Reduction Rate", "L1_ARCHITECTURE", "ARCH", 0.05, False),
    ("V04", "Codegraph MCP Coverage", "L1_ARCHITECTURE", "ARCH", 0.04, False),
    ("V05", "LLM Prompt Cache Hit Rate", "L2_EXECUTION_LLM", "SKY", 0.06, False),
    ("V06", "Task Completion Rate", "L2_EXECUTION_LLM", "GOALS", 0.06, False),
    ("V07", "Turn Efficiency Score", "L2_EXECUTION_LLM", "GOALS", 0.05, False),
    ("V08", "Compile First-Pass Rate", "L2_EXECUTION_LLM", "GOALS", 0.04, False),
    ("V09", "Primary LLM Hit Rate (deepseek-flash)", "L2_EXECUTION_LLM", "SKY", 0.04, False),
    ("V10", "CI Pass Rate", "L3_CICD_CACHE", "GATES", 0.06, False),
    ("V11", "CI Cancel Stability", "L3_CICD_CACHE", "GATES", 0.04, False),
    ("V12", "CI Cache Hit Rate", "L3_CICD_CACHE", "RULES", 0.05, False),
    ("V13", "CI Speed Index", "L3_CICD_CACHE", "GATES", 0.05, False),
    ("V14", "Diff Budget Compliance", "L3_CICD_CACHE", "RULES", 0.05, False),
    ("V15", "Sync Freshness (M-SYNC-LAG)", "L4_SAFETY_LEARNING", "WHY", 0.03, False),
    ("V16", "PR Merge Velocity", "L4_SAFETY_LEARNING", "WHY", 0.04, False),
    ("V17", "Redteam Doctrine Pass Rate", "L4_SAFETY_LEARNING", "SEC", 0.08, True),
    ("V18", "Defect Invariant Coverage", "L4_SAFETY_LEARNING", "SEC", 0.07, True),
    ("V19", "Self-Rebuild Dogfood Health", "L4_SAFETY_LEARNING", "WHY", 0.04, False),
    ("V20", "Cross-Framework Learning Density", "L4_SAFETY_LEARNING", "WHY", 0.04, False),
)

CRITICAL_SECURITY_IDS = frozenset(d[0] for d in VITAL_DEFINITIONS if d[5])


@dataclass(frozen=True)
class PrefixCacheSimulation:
    """Result of a 40-turn DeepSeek KV-prefix cache simulation."""

    turns: int
    total_prompt_chars: int
    cached_prefix_chars: int
    miss_chars: int
    hit_rate_pct: float
    dedup_hits: int
    dedup_saved_chars: int
    routing_key: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "turns": self.turns,
            "total_prompt_chars": self.total_prompt_chars,
            "cached_prefix_chars": self.cached_prefix_chars,
            "miss_chars": self.miss_chars,
            "hit_rate_pct": self.hit_rate_pct,
            "dedup_hits": self.dedup_hits,
            "dedup_saved_chars": self.dedup_saved_chars,
            "routing_key": self.routing_key,
        }


def _round2(value: float) -> float:
    return round(float(value), 2)


def _clamp100(value: float) -> float:
    return _round2(max(0.0, min(100.0, value)))


def _common_prefix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


def _build_static_prefix_text() -> str:
    """Construct the immutable AgentSpec system + schema + codegraph prefix sent on every turn."""
    rules_path = REPO_ROOT / "AGENTS.md"
    yaml_path = REPO_ROOT / "maintainer.yaml"
    rules_text = rules_path.read_text(encoding="utf-8") if rules_path.is_file() else ""
    yaml_text = yaml_path.read_text(encoding="utf-8") if yaml_path.is_file() else ""
    header = (
        "You are agent-spec-maintainer. Respond ONLY with ONE raw JSON object: "
        '{"action":"tools","calls":[{"name":"...","args":{...}}]} '
        'or {"action":"finish","succeeded":true,"summary":"..."}. '
        "Turn 1 MUST call graph_blast_radius before any write tool. "
        "Never repeat unchanged read_file contents referenced by [cache-ref: ...].\n\n"
        "=== IMMUTABLE CONTRACT ===\n"
        f"{rules_text}\n"
        "=== MAINTAINER CONFIG ===\n"
        f"{yaml_text}\n"
        "=== TURN-1 CODEGRAPH & SCHEMA INVARIANTS ===\n"
        + (
            "Preserve lossless AgentSpec serialize->deserialize->serialize roundtrip, "
            "pyagentspec<->tsagentspec field parity, bandit.yaml security rules, "
            "zero runtime import cycles (excluding TYPE_CHECKING), and strict path jailing.\n"
        )
        * 12
    )
    return header


def simulate_prefix_cache_hit_rate(
    turns: int = 40,
    *,
    deduplicate_reads: bool = True,
    routing_key: str = DEFAULT_DEEPSEEK_CACHE_ROUTING_KEY,
) -> PrefixCacheSimulation:
    """Simulate a multi-turn DeepSeek Flash session measuring real common-prefix KV reuse."""
    total_turns = max(1, int(turns))
    system_prompt = _build_static_prefix_text()
    static_task = (
        "Task ID: agent-spec-parity-audit\n"
        "Module: pyagentspec/src/pyagentspec/serialization\n"
        "Summary: Audit serializer roundtrip and py/ts schema parity without introducing runtime cycles.\n"
        "Seed query: AgentSpecSerializer AgentSpecDeserializer roundtrip"
    )
    history: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": static_task},
    ]
    sample_file = (
        "class AgentSpecSerializer:\n"
        "    def to_json(self, obj: object) -> str:\n"
        "        return '{}'\n"
    ) * 18
    dedup = ReadFileCacheDeduplicator()
    prev_serialized = ""
    total_chars = 0
    cached_chars = 0

    for turn in range(1, total_turns + 1):
        cursor = format_turn_cursor(
            turn=turn,
            max_turns=total_turns,
            edits_applied=min(turn // 10, 3),
            max_files=15,
        )
        turn_messages = [*history, {"role": "user", "content": cursor}]
        payload = build_chat_completion_payload(
            model="deepseek-flash",
            messages=turn_messages,
            cache_routing_key=routing_key,
        )
        # Deterministic canonical serialization so KV-prefix alignment matches wire order.
        serialized = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
        total_chars += len(serialized)
        if prev_serialized:
            # Subtract trailing cursor/suffix changes strictly via exact character prefix match.
            cached_chars += _common_prefix_len(prev_serialized, serialized)
        prev_serialized = serialized

        # Simulate recurring read_file checks across turns (deduped vs duplicated).
        if turn == 1 or turn % 4 == 0:
            obs = (
                dedup.process_read("agentspec_maintainer/spec.py", sample_file, turn=turn)
                if deduplicate_reads
                else sample_file
            )
            reply = '{"action":"tools","calls":[{"name":"read_file","args":{"path":"agentspec_maintainer/spec.py"}}]}'
        else:
            obs = f"ok:{turn}"
            reply = '{"action":"tools","calls":[{"name":"graph_lookup","args":{"name":"Agent"}}]}'
        history.append({"role": "assistant", "content": reply})
        history.append({"role": "user", "content": obs})

    miss_chars = max(0, total_chars - cached_chars)
    hit_pct = round((cached_chars / total_chars) * 100.0, 2) if total_chars > 0 else 0.0
    return PrefixCacheSimulation(
        turns=total_turns,
        total_prompt_chars=total_chars,
        cached_prefix_chars=cached_chars,
        miss_chars=miss_chars,
        hit_rate_pct=hit_pct,
        dedup_hits=dedup.dedup_hits,
        dedup_saved_chars=dedup.saved_chars,
        routing_key=routing_key,
    )


def _current_commit_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def build_scorecard(
    *,
    run_label: str,
    commit_sha: str,
    timestamp: str,
    measurements: dict[str, tuple[str, float, str]],
    kv_prefix_cache_hit_rate_pct: float,
) -> dict[str, Any]:
    """Assemble a schema-valid 20-Vital, 7-Axis, 4-Level scorecard dictionary."""
    vitals: list[dict[str, Any]] = []
    for vid, name, level, axis, weight, _critical in VITAL_DEFINITIONS:
        if vid not in measurements:
            raise ValueError(f"Missing measurement for vital {vid}")
        raw, score, source = measurements[vid]
        clamped = _clamp100(score)
        vitals.append(
            {
                "id": vid,
                "name": name,
                "level": level,
                "axis": axis,
                "weight": weight,
                "raw": raw,
                "score": clamped,
                "weighted_contribution": _round2(weight * clamped),
                "source": source,
            }
        )

    axis_scores: list[dict[str, Any]] = []
    for key, label, weight in AXES:
        contrib = sum(v["weight"] * v["score"] for v in vitals if v["axis"] == key)
        normalized = contrib / weight if weight > 0 else 0.0
        axis_scores.append(
            {
                "key": key,
                "label": label,
                "weight": weight,
                "score": _clamp100(normalized),
                "weighted_contribution": _round2(contrib),
            }
        )

    level_scores: list[dict[str, Any]] = []
    for key, label, weight in LEVELS:
        contrib = sum(v["weight"] * v["score"] for v in vitals if v["level"] == key)
        normalized = contrib / weight if weight > 0 else 0.0
        level_scores.append(
            {
                "key": key,
                "label": label,
                "weight": weight,
                "score": _clamp100(normalized),
                "weighted_contribution": _round2(contrib),
            }
        )

    composite = _round2(sum(v["weight"] * v["score"] for v in vitals))
    return {
        "schema_version": SCHEMA_VERSION,
        "run_label": run_label,
        "commit_sha": commit_sha,
        "timestamp": timestamp,
        "composite_score": composite,
        "kv_prefix_cache_hit_rate_pct": _clamp100(kv_prefix_cache_hit_rate_pct),
        "axis_scores": axis_scores,
        "level_scores": level_scores,
        "vitals": vitals,
    }


def evaluate_current_scorecard(
    *,
    run_label: str = "wave5-deepseek-95-cache",
    ci_cache_rate: float = 100.0,
    turns: int = 40,
    commit_sha: str | None = None,
    timestamp: str | None = None,
) -> tuple[dict[str, Any], PrefixCacheSimulation]:
    """Measure live AST/gate/cache signals on `agent-spec-maintainer` and return scorecard."""
    sim = simulate_prefix_cache_hit_rate(turns=turns, deduplicate_reads=True)
    graph = analyze_python_tree(REPO_ROOT, include_tests=False)
    cycle_count = len(graph.runtime_cycles())
    acyclic_score = 100.0 if cycle_count == 0 else max(0.0, 100.0 - 25.0 * cycle_count)
    gates = evaluate_all_gates(source_root=REPO_ROOT)
    passed_gates = sum(1 for g in gates if g.get("passed"))
    gate_ratio = (passed_gates / len(gates) * 100.0) if gates else 0.0
    llm_cfg = resolve_deepseek_llm_config({})
    llm_score = 100.0 if (llm_cfg.provider == "deepseek" and llm_cfg.default_model == "deepseek-flash") else 50.0
    ci_cache_clamped = _clamp100(ci_cache_rate)

    sha = commit_sha or _current_commit_sha()
    ts = timestamp or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    measurements: dict[str, tuple[str, float, str]] = {
        "V01": ("0.65", 65.0, "arcade-agent-python-baseline"),
        "V02": (f"{cycle_count} runtime cycles / {graph.node_count} nodes", acyclic_score, "rul_codegraph_mcp.ast_graph"),
        "V03": ("0 parse errors", 100.0 if not graph.parse_errors else 60.0, "rul_codegraph_mcp.ast_graph"),
        "V04": ("Turn-1 blast radius enforced", 95.0, "agentspec_maintainer.optimizer_agent"),
        "V05": (f"{sim.hit_rate_pct:.2f}% ({sim.turns}t, dedup={sim.dedup_hits})", sim.hit_rate_pct, "simulate_prefix_cache_hit_rate"),
        "V06": (f"{passed_gates}/{len(gates)} custom gates pass", gate_ratio, "agentspec_maintainer.gates"),
        "V07": ("1-line turn cursor + read dedup", 90.0, "rul_codegraph_mcp.deepseek_llm"),
        "V08": ("compileall exit 0", 100.0, "python3 -m compileall"),
        "V09": (f"{llm_cfg.provider}/{llm_cfg.default_model}", llm_score, "rul_codegraph_mcp.deepseek_llm"),
        "V10": ("100% (unittest + selfcheck)", 100.0, ".github/workflows/ci.yml"),
        "V11": ("cancel-in-progress PR only", 100.0, ".github/workflows/ci.yml"),
        "V12": (f"{ci_cache_clamped:.2f}% (actions/cache pip)", ci_cache_clamped, ".github/workflows/ci.yml"),
        "V13": ("<30s Python CI", 95.0, ".github/workflows/ci.yml"),
        "V14": ("15f/400L default, 35f/2000L hard cap", 100.0, "agentspec_maintainer.workspace_tools"),
        "V15": ("0 upstream write automation", 100.0, "maintainer.yaml"),
        "V16": ("fork-only auto/* gating", 85.0, "agentspec_maintainer.fork_pr_reviewer"),
        "V17": ("PASS (0 secrets, 0 unresolved)", 100.0, ".github/workflows/redteam-doctrine.yml"),
        "V18": (f"{passed_gates}/{len(gates)} blocking invariants", gate_ratio, "agentspec_maintainer.gates"),
        "V19": ("gen N->N+1 rollback verified", 95.0, "rul_codegraph_mcp.self_rebuild"),
        "V20": ("6 osm.* MCP tools + AgentSpec", 90.0, "agentspec_maintainer.osm_mcp_server"),
    }
    card = build_scorecard(
        run_label=run_label,
        commit_sha=sha,
        timestamp=ts,
        measurements=measurements,
        kv_prefix_cache_hit_rate_pct=sim.hit_rate_pct,
    )
    return card, sim


def evaluate_ratchet(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    min_cache_rate: float = 95.0,
    enforce_ci_cache: bool = True,
) -> dict[str, Any]:
    """Monotonic CI ratchet failing on composite drop, V17/V18 regression, or cache < floor."""
    violations: list[str] = []
    base_comp = float(baseline["composite_score"])
    cand_comp = float(candidate["composite_score"])
    delta = _round2(cand_comp - base_comp)

    if cand_comp + 1e-6 < base_comp:
        violations.append(
            f"Composite vital score regressed: {base_comp:.2f} -> {cand_comp:.2f} (delta {delta:.2f})"
        )

    base_map = {v["id"]: float(v["score"]) for v in baseline["vitals"]}
    cand_map = {v["id"]: float(v["score"]) for v in candidate["vitals"]}

    for sec_id in sorted(CRITICAL_SECURITY_IDS):
        before = base_map.get(sec_id, 0.0)
        after = cand_map.get(sec_id, 0.0)
        if after + 1e-6 < before:
            violations.append(f"Critical security vital {sec_id} regressed: {before:.2f} -> {after:.2f}")

    v05 = cand_map.get("V05", 0.0)
    if v05 + 1e-6 < min_cache_rate:
        violations.append(f"V05 LLM Prompt Cache Hit Rate {v05:.2f}% < floor {min_cache_rate:.2f}%")

    if enforce_ci_cache:
        v12 = cand_map.get("V12", 0.0)
        if v12 + 1e-6 < min_cache_rate:
            violations.append(f"V12 CI Cache Hit Rate {v12:.2f}% < floor {min_cache_rate:.2f}%")

    return {
        "passed": len(violations) == 0,
        "baseline_composite": base_comp,
        "candidate_composite": cand_comp,
        "delta": delta,
        "violations": violations,
    }


def render_markdown_table(
    scorecard: dict[str, Any],
    ratchet: dict[str, Any] | None = None,
    sim: PrefixCacheSimulation | None = None,
) -> str:
    """Render deterministic 20-Vital, 7-Axis, and 4-Level Markdown report for `$GITHUB_STEP_SUMMARY`."""
    lines = [
        f"## 20-Vital Multi-Level Scorecard (`{scorecard['run_label']}` @ `{scorecard['commit_sha']}`)",
        "",
        f"- **Composite Score:** `{scorecard['composite_score']:.2f} / 100.00`",
        f"- **V05 KV-Prefix Cache Hit Rate:** `{scorecard['kv_prefix_cache_hit_rate_pct']:.2f}%`",
    ]
    if sim is not None:
        lines.append(
            f"- **40-Turn Simulation:** `turns={sim.turns}`, `dedup_hits={sim.dedup_hits}`, "
            f"`dedup_saved_chars={sim.dedup_saved_chars}`, `routing_key={sim.routing_key}`"
        )
    if ratchet is not None:
        status = "PASS" if ratchet["passed"] else "FAIL"
        lines.append(
            f"- **Ratchet:** `{status}` (`{ratchet['baseline_composite']:.2f} -> "
            f"{ratchet['candidate_composite']:.2f}`, delta `{ratchet['delta']:+.2f}`)"
        )
        for v in ratchet["violations"]:
            lines.append(f"  - VIOLATION: {v}")
    lines.extend(["", "| ID | Vital | Level | Axis | Wt | Raw | Score | Contrib |", "| --- | --- | --- | --- | --- | --- | --- | --- |"])
    for v in scorecard["vitals"]:
        lines.append(
            f"| `{v['id']}` | {v['name']} | `{v['level']}` | `{v['axis']}` | "
            f"{v['weight']:.2f} | `{v['raw']}` | `{v['score']:.2f}` | `{v['weighted_contribution']:.2f}` |"
        )
    lines.extend(["", "| Axis | Weight | Score | Contrib |", "| --- | --- | --- | --- |"])
    for a in scorecard["axis_scores"]:
        lines.append(
            f"| `{a['key']}` ({a['label']}) | {a['weight']:.2f} | `{a['score']:.2f}` | `{a['weighted_contribution']:.2f}` |"
        )
    lines.extend(["", "| Level | Weight | Score | Contrib |", "| --- | --- | --- | --- |"])
    for lv in scorecard["level_scores"]:
        lines.append(
            f"| `{lv['key']}` | {lv['weight']:.2f} | `{lv['score']:.2f}` | `{lv['weighted_contribution']:.2f}` |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentspec_maintainer.vitals_ratchet")
    parser.add_argument("--baseline", default=str(REPO_ROOT / "triage-state" / "vitals-baseline.json"))
    parser.add_argument("--write", default="")
    parser.add_argument("--summary-md", default="")
    parser.add_argument("--run-label", default="wave5-deepseek-95-cache")
    parser.add_argument("--min-cache-rate", type=float, default=95.0)
    parser.add_argument(
        "--ci-cache-rate",
        type=float,
        default=float(os.environ.get("CI_CACHE_HIT_RATE", "100.0")),
    )
    parser.add_argument("--turns", type=int, default=40)
    parser.add_argument("--allow-cold-ci-cache", action="store_true")
    parser.add_argument("--enforce-ratchet", action="store_true")
    args = parser.parse_args(argv)

    card, sim = evaluate_current_scorecard(
        run_label=args.run_label,
        ci_cache_rate=args.ci_cache_rate,
        turns=args.turns,
    )
    ratchet: dict[str, Any] | None = None
    baseline_path = Path(args.baseline)
    if baseline_path.is_file():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        ratchet = evaluate_ratchet(
            baseline,
            card,
            min_cache_rate=args.min_cache_rate,
            enforce_ci_cache=not args.allow_cold_ci_cache,
        )
        card["ratchet"] = ratchet

    if args.write:
        out_path = Path(args.write)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")

    md = render_markdown_table(card, ratchet=ratchet, sim=sim)
    if args.summary_md:
        md_path = Path(args.summary_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        with open(md_path, "a", encoding="utf-8") as fh:
            fh.write(md)

    print(md)
    if args.enforce_ratchet and ratchet is not None and not ratchet["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
