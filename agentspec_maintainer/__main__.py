# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""CLI entrypoint for the standalone `agent-spec-maintainer`."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Any

from rul_codegraph_mcp.client import run_codegraph_session
from rul_codegraph_mcp.deepseek_llm import DeepSeekFlashLlmClient, resolve_deepseek_llm_config
from rul_codegraph_mcp.self_rebuild import install_fork_into_venv, run_rebuild_and_rerun
from rul_codegraph_mcp.yaml_lite import load_yaml_file

from .gates import evaluate_all_gates, run_custom_gate
from .optimizer_agent import (
    AgentSpecCodeOptimizerAgent,
    OptimizationTask,
    default_self_tasks,
)
from .spec import load_pyagentspec_adapter
from .vitals_ratchet import evaluate_current_scorecard, evaluate_ratchet
from .workspace_tools import CodingWorkspaceTools

REPO_ROOT = Path(__file__).resolve().parents[1]
# Documented pre-existing runtime SCC cycles in oracle/agent-spec (89e49ed8) pyagentspec/src.
REAL_FORK_BASELINE_CYCLES = 4


def _build_offline_diagnosis_llm(
    mode: str,
    *,
    dry_run: bool = False,
    api_key_configured: bool = False,
):
    """Deterministic read-only 2-turn planner used for dry-run or unconfigured LLM key."""
    state = {"turn": 0}
    if dry_run and api_key_configured:
        reason = "dry_run=True (live LLM call skipped)"
    elif dry_run and not api_key_configured:
        reason = "dry_run=True and DEEPSEEK_API_KEY not configured"
    else:
        reason = "DEEPSEEK_API_KEY not configured"

    def _call(_messages: list[dict[str, str]]) -> str:
        state["turn"] += 1
        if state["turn"] == 1:
            return json.dumps(
                {
                    "action": "tools",
                    "calls": [
                        {"name": "graph_blast_radius", "args": {"query_text": mode}},
                        {"name": "git_diff_summary", "args": {}},
                    ],
                }
            )
        return json.dumps(
            {
                "action": "finish",
                "succeeded": False,
                "summary": f"Offline read-only diagnosis completed for mode={mode} ({reason}).",
            }
        )

    return _call


def _resolve_tasks(mode: str, issue_number: str) -> list[OptimizationTask]:
    if mode == "dogfood-self":
        return default_self_tasks()
    if mode == "bug-fix":
        label = f"issue-{issue_number}" if issue_number else "open-issue"
        return [
            OptimizationTask(
                task_id=f"bug-fix-{label}",
                module="pyagentspec/src/pyagentspec",
                summary=f"Investigate and fix upstream oracle/agent-spec#{issue_number or 'triage'} on fork AIKitLLC/agent-spec.",
                seed_query=f"AgentSpec issue {issue_number or 'serialization parity'}",
            )
        ]
    return [
        OptimizationTask(
            task_id="arcade-serialization-parity",
            module="pyagentspec/src/pyagentspec/serialization",
            summary="Reduce Level-2 cycle/smell pressure while preserving lossless AgentSpec serde and py/ts parity.",
            seed_query="AgentSpecSerializer AgentSpecDeserializer roundtrip",
        ),
        OptimizationTask(
            task_id="arcade-security-bandit",
            module="pyagentspec/src/pyagentspec/tools",
            summary="Ensure AST Bandit security hygiene and clean MCP stdio teardown across tool wrappers.",
            seed_query="MCPToolBox ClientTool ServerTool",
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    cfg = load_yaml_file(REPO_ROOT / "maintainer.yaml")
    cg_cfg = cfg.get("rul_codegraph_mcp") or {}
    cfg_hops = int(cg_cfg.get("blast_radius_hops", 2))
    cfg_max_nodes = int(cg_cfg.get("max_blast_radius_nodes", 800))

    parser = argparse.ArgumentParser(prog="agentspec_maintainer")
    parser.add_argument(
        "--mode",
        choices=(
            "selfcheck",
            "rebuild-and-rerun",
            "codegraph-improve",
            "arcade-improve",
            "bug-fix",
            "dogfood-self",
        ),
        default="selfcheck",
    )
    parser.add_argument("--fork-dir", default=os.environ.get("AGENTSPEC_FORK_DIR", ""))
    parser.add_argument(
        "--mcp-bin",
        default=os.environ.get("OSM_RULITE_MCP_BIN", os.path.expanduser("~/.local/bin/rulite-mcp")),
    )
    parser.add_argument("--issue-number", default="")
    parser.add_argument("--receipt-out", default="")
    parser.add_argument(
        "--manifest-out",
        default=str(REPO_ROOT / "triage-state" / "runtime-manifest.json"),
    )
    parser.add_argument("--output-json", default="")
    parser.add_argument("--output-md", default="")
    parser.add_argument("--only-gate", default="")
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--max-stagnant", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true", default=False)
    parser.add_argument("--open-pr", action="store_true", default=False)
    parser.add_argument("--write-state", action="store_true")
    args = parser.parse_args(argv)

    fork_dir = (
        Path(args.fork_dir).resolve()
        if args.fork_dir and Path(args.fork_dir).is_dir()
        else None
    )
    is_real_fork = bool(fork_dir and (fork_dir / "pyagentspec" / "src").is_dir())
    source_root = fork_dir / "pyagentspec" / "src" if is_real_fork and fork_dir else REPO_ROOT
    baseline_cycles = REAL_FORK_BASELINE_CYCLES if is_real_fork else 0
    mcp_bin = args.mcp_bin if Path(os.path.expanduser(args.mcp_bin)).is_file() else None
    default_receipt = REPO_ROOT / "triage-state" / "benchmarks" / "codegraph-receipt.json"
    receipt_out: str | None = (
        args.receipt_out
        if args.receipt_out
        else (str(default_receipt) if args.write_state else None)
    )

    if args.only_gate:
        res = run_custom_gate(
            args.only_gate,
            source_root=source_root,
            fork_dir=fork_dir,
            mcp_bin=mcp_bin,
            receipt_out=receipt_out,
            hops=cfg_hops,
            max_blast_radius_nodes=cfg_max_nodes,
            baseline_runtime_cycles=baseline_cycles,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1

    def _run_checks(generation: int) -> tuple[list[dict], dict]:
        adapter = load_pyagentspec_adapter()
        gates = evaluate_all_gates(
            source_root=source_root,
            fork_dir=fork_dir,
            mcp_bin=mcp_bin,
            receipt_out=receipt_out,
            generation=generation,
            hops=cfg_hops,
            max_blast_radius_nodes=cfg_max_nodes,
            baseline_runtime_cycles=baseline_cycles,
        )
        receipt = next(
            (g["codegraph_receipt"] for g in gates if "codegraph_receipt" in g), None
        )
        codegraph_ok = True if receipt is None else bool(receipt.get("passed", False))
        summary = {
            "project": "agent-spec",
            "maintainer_repo": "AIKitLLC/agent-spec-maintainer",
            "mode": args.mode,
            "generation": generation,
            "adapter_backend": adapter.backend,
            "adapter_version": adapter.version,
            "llm_provider": resolve_deepseek_llm_config().to_summary(),
            "mcp_live": mcp_bin is not None,
            "codegraph_passed": codegraph_ok,
            "codegraph_receipt": receipt,
            "custom_gates": [
                {k: v for k, v in g.items() if k != "codegraph_receipt"} for g in gates
            ],
            "all_passed": all(g["passed"] for g in gates) and codegraph_ok,
        }
        return gates, summary

    if args.mode in ("arcade-improve", "bug-fix", "dogfood-self"):
        target_root = REPO_ROOT if args.mode == "dogfood-self" else (fork_dir or REPO_ROOT)
        target_repo = (
            "AIKitLLC/agent-spec-maintainer"
            if args.mode == "dogfood-self"
            else "AIKitLLC/agent-spec"
        )
        ws = CodingWorkspaceTools(target_root)
        llm_cfg = resolve_deepseek_llm_config()
        if llm_cfg.api_key_configured and not args.dry_run:
            llm_client = DeepSeekFlashLlmClient()
            llm_call = lambda msgs: llm_client.chat_completion(msgs).content  # noqa: E731
            llm_mode = "live-deepseek-flash"
        else:
            llm_call = _build_offline_diagnosis_llm(
                args.mode,
                dry_run=args.dry_run,
                api_key_configured=llm_cfg.api_key_configured,
            )
            llm_mode = "offline-diagnosis"

        def _cg_handler(name: str, cg_args: dict[str, Any]) -> dict[str, Any]:
            if mcp_bin:
                try:
                    return run_codegraph_session(
                        project="agent-spec",
                        source_root=source_root,
                        binary_path=mcp_bin,
                        seed_queries=[str(cg_args.get("query_text", args.mode))],
                        lookup_symbols=["AgentSpec"],
                        hops=cfg_hops,
                        max_blast_radius_nodes=cfg_max_nodes,
                        baseline_runtime_cycles=baseline_cycles,
                    )
                except Exception as exc:
                    return {"tool": name, "ok": False, "error": str(exc)}
            return {"tool": name, "mode": "offline-fallback", "query": cg_args.get("query_text", "")}

        agent = AgentSpecCodeOptimizerAgent(
            workspace=ws,
            llm_call=llm_call,
            codegraph_call=_cg_handler,
            max_turns=args.max_turns,
            max_stagnant_attempts=args.max_stagnant,
        )
        tasks = _resolve_tasks(args.mode, args.issue_number.strip())
        batch = agent.run_with_rotation(tasks, mode=args.mode)
        _, gate_summary = _run_checks(0)

        baseline_path = REPO_ROOT / "triage-state" / "vitals-baseline.json"
        vitals_before = (
            json.loads(baseline_path.read_text(encoding="utf-8"))
            if baseline_path.is_file()
            else None
        )
        vitals_after, _ = evaluate_current_scorecard(
            run_label=f"wave8-{args.mode}",
            ci_cache_rate=100.0,
        )
        ratchet_ok = (
            bool(evaluate_ratchet(vitals_before, vitals_after, min_cache_rate=95.0)["passed"])
            if vitals_before
            else True
        )

        pr_result: dict[str, Any] | None = None
        if args.open_pr and batch.winning_task_id and gate_summary["all_passed"] and ratchet_ok:
            date_tag = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
            prefix = "auto/fix-" if args.mode == "bug-fix" else "auto/arcade-"
            branch = f"{prefix}{batch.winning_task_id}-{date_tag}"
            pr_res = ws.create_branch_commit_pr(
                target_repo=target_repo,
                branch=branch,
                commit_message=f"chore({args.mode}): {batch.winning_task_id}",
                pr_title=f"[{args.mode}] {batch.winning_task_id}",
                dry_run=args.dry_run,
                vitals_before=vitals_before,
                vitals_after=vitals_after,
            )
            pr_result = {"ok": pr_res.ok, "message": pr_res.message, "branch": branch, "target_repo": target_repo}

        payload = {
            "project": "agent-spec",
            "mode": args.mode,
            "target_repo": target_repo,
            "llm_mode": llm_mode,
            "dry_run": args.dry_run,
            "batch": batch.to_dict(),
            "gates": gate_summary,
            "vitals_composite": vitals_after.get("composite_score"),
            "vitals_v05_cache_pct": vitals_after.get("kv_prefix_cache_hit_rate_pct"),
            "ratchet_passed": ratchet_ok,
            "pr_action": pr_result,
            "all_passed": bool(gate_summary["all_passed"]) and ratchet_ok,
        }
        rendered_json = json.dumps(payload, indent=2) + "\n"
        if args.output_json:
            out_j = Path(args.output_json)
            out_j.parent.mkdir(parents=True, exist_ok=True)
            out_j.write_text(rendered_json, encoding="utf-8")
        if args.output_md:
            out_m = Path(args.output_md)
            out_m.parent.mkdir(parents=True, exist_ok=True)
            md_lines = [
                f"## agent-spec-maintainer — `{args.mode}`",
                "",
                f"- **Target repo:** `{target_repo}` (`llm_mode={llm_mode}`, `dry_run={args.dry_run}`)",
                f"- **Deliverable:** `{batch.deliverable_kind}` (`winning_task_id={batch.winning_task_id or 'none'}`)",
                f"- **Attempted tasks:** `{len(batch.attempted_tasks)}` (skipped cooled-down: `{len(batch.skipped_cooled_down)}`)",
                f"- **Gates passed:** `{gate_summary['all_passed']}` | **Vitals ratchet:** `{ratchet_ok}` (`composite={vitals_after.get('composite_score')}`, `V05={vitals_after.get('kv_prefix_cache_hit_rate_pct')}%`)",
                "",
            ]
            for r in batch.attempted_tasks:
                md_lines.append(
                    f"- `{r.task_id}`: succeeded=`{r.succeeded}`, stagnated=`{r.stagnated}`, turns=`{r.turns_used}` — {r.reason}"
                )
            out_m.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        print(rendered_json)
        return 0 if payload["all_passed"] else 1

    if args.mode == "rebuild-and-rerun":
        last_summary: dict = {}

        def _build(drift) -> None:  # type: ignore[no-untyped-def]
            if fork_dir and (fork_dir / "pyagentspec").is_dir():
                install_fork_into_venv(
                    venv_dir=REPO_ROOT / ".dogfood-venv",
                    package_dir=fork_dir / "pyagentspec",
                    editable=True,
                )

        def _rerun(gen: int) -> tuple[bool, str]:
            nonlocal last_summary
            _, last_summary = _run_checks(gen)
            ok = bool(last_summary["all_passed"])
            msg = (
                "all agent-spec gates passed"
                if ok
                else "one or more agent-spec gates failed"
            )
            return ok, msg

        result = run_rebuild_and_rerun(
            project="agent-spec",
            runtime_name="pyagentspec",
            manifest_path=args.manifest_out,
            fork_dir=fork_dir,
            watched_paths=(
                ["pyagentspec/src", "pyagentspec/pyproject.toml", "tsagentspec/src", "bandit.yaml"]
                if fork_dir
                else ["agentspec_maintainer", "rul_codegraph_mcp"]
            ),
            fallback_source_root=REPO_ROOT,
            build_fn=_build if fork_dir else None,
            rerun_fn=_rerun,
            rollback_on_gate_failure=True,
        )
        print(json.dumps({"rebuild": result.to_dict(), "summary": last_summary}, indent=2))
        return 0 if result.rerun_passed else 1

    _, summary = _run_checks(0)
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
