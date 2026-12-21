# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""CLI entrypoint for the standalone `agent-spec-maintainer`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from rul_codegraph_mcp.deepseek_llm import resolve_deepseek_llm_config
from rul_codegraph_mcp.self_rebuild import install_fork_into_venv, run_rebuild_and_rerun
from rul_codegraph_mcp.yaml_lite import load_yaml_file

from .gates import evaluate_all_gates, run_custom_gate
from .spec import load_pyagentspec_adapter

REPO_ROOT = Path(__file__).resolve().parents[1]
# Documented pre-existing runtime SCC cycles in oracle/agent-spec (89e49ed8) pyagentspec/src.
REAL_FORK_BASELINE_CYCLES = 4


def main(argv: list[str] | None = None) -> int:
    cfg = load_yaml_file(REPO_ROOT / "maintainer.yaml")
    cg_cfg = cfg.get("rul_codegraph_mcp") or {}
    cfg_hops = int(cg_cfg.get("blast_radius_hops", 2))
    cfg_max_nodes = int(cg_cfg.get("max_blast_radius_nodes", 800))

    parser = argparse.ArgumentParser(prog="agentspec_maintainer")
    parser.add_argument(
        "--mode",
        choices=("selfcheck", "rebuild-and-rerun", "codegraph-improve"),
        default="selfcheck",
    )
    parser.add_argument("--fork-dir", default=os.environ.get("AGENTSPEC_FORK_DIR", ""))
    parser.add_argument(
        "--mcp-bin",
        default=os.environ.get("OSM_RULITE_MCP_BIN", os.path.expanduser("~/.local/bin/rulite-mcp")),
    )
    parser.add_argument("--receipt-out", default="")
    parser.add_argument(
        "--manifest-out",
        default=str(REPO_ROOT / "triage-state" / "runtime-manifest.json"),
    )
    parser.add_argument("--only-gate", default="")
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
