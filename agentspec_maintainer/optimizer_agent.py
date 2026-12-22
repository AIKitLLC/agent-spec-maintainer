# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Autonomous AgentSpec code optimizer with batched JSON tool loop, cooldown, and lessons."""

from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from rul_codegraph_mcp.deepseek_llm import ReadFileCacheDeduplicator, format_turn_cursor

from .workspace_tools import CodingWorkspaceTools

CODEGRAPH_TOOLS = frozenset({"graph_blast_radius", "graph_lookup", "semantic_search"})
_MUTATING_TOOLS = frozenset({"edit_file", "create_file", "write_file", "delete_file", "move_file"})
_MAX_TURNS_DEFAULT = 24
_DEFAULT_COOLDOWN_HOURS = 12.0
_DEFAULT_MAX_STAGNANT_ATTEMPTS = 3

# Single source of truth for static prompt tool schemas (100% 1:1 with CodingWorkspaceTools.dispatch + codegraph + finish).
PROMPT_TOOL_SCHEMAS: dict[str, tuple[str, ...]] = {
    # Workspace read/search tools
    "list_files": ("subdir", "limit"),
    "search_code": ("pattern", "subdir", "max_hits"),
    "read_file": ("path", "start_line", "end_line"),
    "git_diff_summary": (),
    # Workspace mutating tools (blocked until Turn-1 graph_blast_radius runs)
    "edit_file": ("path", "old_text", "new_text"),
    "create_file": ("path", "content"),
    "write_file": ("path", "content"),
    "delete_file": ("path",),
    "move_file": ("src", "dst"),
    "revert_file": ("path",),
    # Build, test, read-only issue lookup, and fork/self PR creation
    "run_build_and_test": ("command_kind", "target", "timeout_sec"),
    "fetch_open_issues": ("repo", "limit"),
    "create_branch_commit_pr": (
        "target_repo",
        "branch",
        "commit_message",
        "pr_title",
        "pr_body",
        "base_branch",
        "dry_run",
    ),
    # rul-codegraph MCP tools
    "graph_blast_radius": ("query_text",),
    "graph_lookup": ("name",),
    "semantic_search": ("query_text",),
    # Loop termination
    "finish": ("succeeded", "summary"),
}

_SCHEMA_LINES = "\n".join(
    f"- {name}({', '.join(keys)})" if keys else f"- {name}()"
    for name, keys in PROMPT_TOOL_SCHEMAS.items()
)

# 100% IMMUTABLE static system prompt — zero timestamps, UUIDs, or turn counters (preserves V05 >= 95% KV cache).
STATIC_SYSTEM_PROMPT: str = (
    "You are agent-spec-maintainer, the autonomous Python OSS Maintainer Agent for Oracle Agent Spec.\n"
    "Respond ONLY with ONE raw JSON object:\n"
    '  {"action":"tools","calls":[{"name":"<tool>","args":{...}}]}\n'
    '  or {"action":"finish","succeeded":true|false,"summary":"..."}\n\n'
    "REPOSITORY CONTEXT:\n"
    "- upstream_repo: oracle/agent-spec (READ-ONLY, upstream_automation: false; NEVER push/comment/open PR upstream)\n"
    "- fork_repo: AIKitLLC/agent-spec (writable fork target for arcade-improve and bug-fix)\n"
    "- self_repo: AIKitLLC/agent-spec-maintainer (writable target for dogfood-self)\n\n"
    "BUILD & TEST COMMANDS:\n"
    "- PYTHONPATH=. pytest -q\n"
    "- python3 -m unittest discover -s tests -v\n"
    "- ruff check --select F,I,W,E4,E7,E9 agentspec_maintainer rul_codegraph_mcp\n"
    "- python3 -m compileall -q agentspec_maintainer rul_codegraph_mcp\n\n"
    "MANDATORY INVARIANTS:\n"
    "- Turn 1 MUST call graph_blast_radius before any mutating tool.\n"
    "- Never repeat unchanged read_file contents referenced by [cache-ref: ...].\n"
    "- Stagnation early-stop: after 3 consecutive non-improving/invalid/empty turns, stop cleanly, record diagnosis, and rotate to the next target.\n"
    "- Preserve lossless AgentSpec serialize->deserialize->serialize roundtrip, pyagentspec<->tsagentspec parity, AST Bandit security, and 0 new runtime import cycles (excluding TYPE_CHECKING).\n\n"
    "TOOL ARGUMENT SCHEMAS:\n"
    f"{_SCHEMA_LINES}"
)


@dataclass(frozen=True)
class OptimizationTask:
    """Single scoped architecture/defect task targeting a package subtree."""

    task_id: str
    module: str
    summary: str
    seed_query: str


@dataclass(frozen=True)
class OptimizerRunResult:
    """Structured outcome of an optimizer run."""

    task_id: str
    succeeded: bool
    turns_used: int
    codegraph_called_turn1: bool
    tool_calls: int
    reason: str
    stagnated: bool = False
    lesson: dict[str, Any] | None = None
    transcript: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class BatchOptimizationReport:
    """Structured deliverable produced across rotated optimization targets."""

    mode: str
    attempted_tasks: list[OptimizerRunResult]
    skipped_cooled_down: list[str]
    winning_task_id: str | None
    deliverable_kind: str  # "pr_ready" | "diagnosis"

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "deliverable_kind": self.deliverable_kind,
            "winning_task_id": self.winning_task_id,
            "skipped_cooled_down": list(self.skipped_cooled_down),
            "attempted_tasks": [
                {
                    "task_id": r.task_id,
                    "succeeded": r.succeeded,
                    "stagnated": r.stagnated,
                    "turns_used": r.turns_used,
                    "codegraph_called_turn1": r.codegraph_called_turn1,
                    "tool_calls": r.tool_calls,
                    "reason": r.reason,
                    "lesson": r.lesson,
                }
                for r in self.attempted_tasks
            ],
        }


def default_self_tasks() -> list[OptimizationTask]:
    """Default target rotation list for `--mode dogfood-self` on `agent-spec-maintainer`."""
    return [
        OptimizationTask(
            task_id="self-spec-serde-audit",
            module="agentspec_maintainer/spec.py",
            summary="Verify lossless AgentSpec serialize/deserialize roundtrip symmetry and edge-case handling.",
            seed_query="AgentSpec serialize deserialize roundtrip",
        ),
        OptimizationTask(
            task_id="self-gates-parity-audit",
            module="agentspec_maintainer/gates.py",
            summary="Verify pyagentspec <-> tsagentspec parity checks and AST Bandit coverage with zero regressions.",
            seed_query="check_py_ts_schema_parity scan_file_security",
        ),
        OptimizationTask(
            task_id="self-workspace-budget-audit",
            module="agentspec_maintainer/workspace_tools.py",
            summary="Verify workspace sandbox containment, build/test runner, and fork/self PR allowlist.",
            seed_query="CodingWorkspaceTools create_branch_commit_pr",
        ),
    ]


def is_task_cooled_down(
    metrics: list[dict[str, Any]],
    *,
    module: str,
    current_base_sha: str,
    max_consecutive_failures: int = 2,
    cooldown_hours: float = _DEFAULT_COOLDOWN_HOURS,
    now: dt.datetime | None = None,
) -> bool:
    """Return True if `module` subtree hit consecutive failures inside the cooldown window."""
    if not metrics:
        return False
    ref_now = now or dt.datetime.now(dt.timezone.utc)
    consecutive = 0
    for entry in reversed(metrics):
        if entry.get("module") != module:
            continue
        if entry.get("base_sha") and entry.get("base_sha") != current_base_sha:
            break
        outcome = str(entry.get("outcome", ""))
        if outcome in ("PR_OPENED", "SUCCEEDED", "MERGED"):
            break
        ts_raw = str(entry.get("timestamp", ""))
        if ts_raw:
            try:
                ts = dt.datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
                if (ref_now - ts).total_seconds() > cooldown_hours * 3600.0:
                    break
            except ValueError:
                pass
        consecutive += 1
        if consecutive >= max_consecutive_failures:
            return True
    return False


def distill_lesson(
    *,
    task: OptimizationTask,
    succeeded: bool,
    reason: str,
    existing_lessons: list[dict[str, Any]] | None = None,
    now: dt.datetime | None = None,
) -> dict[str, Any]:
    """Produce a deduplicatable Reflector lesson record from a run outcome."""
    ref_now = now or dt.datetime.now(dt.timezone.utc)
    slug = re.sub(r"[^a-z0-9]+", "-", task.task_id.lower()).strip("-") or "task"
    rule_text = (
        f"On {task.module}, Turn-1 graph_blast_radius followed by sandboxed edits resolved: {reason}"
        if succeeded
        else f"On {task.module}, avoid repeating failure pattern: {reason}"
    )
    norm_rule = re.sub(r"\s+", " ", rule_text.strip().lower())
    for prior in existing_lessons or []:
        prior_norm = re.sub(r"\s+", " ", str(prior.get("rule", "")).strip().lower())
        if prior_norm == norm_rule:
            return {
                **prior,
                "applied_count": int(prior.get("applied_count", 1)) + 1,
                "success_count": int(prior.get("success_count", 0)) + (1 if succeeded else 0),
                "updated_at": ref_now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
    return {
        "id": f"LESSON-PY-{slug.upper()[:40]}",
        "scope": "project",
        "language_family": "PY",
        "module": task.module,
        "rule": rule_text[:280],
        "applied_count": 1,
        "success_count": 1 if succeeded else 0,
        "updated_at": ref_now.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


class AgentSpecCodeOptimizerAgent:
    """Bounded batched-JSON tool loop enforcing Turn-1 `rul-codegraph` blast radius and stagnation early-stop."""

    def __init__(
        self,
        *,
        workspace: CodingWorkspaceTools,
        llm_call: Callable[[list[dict[str, str]]], str],
        codegraph_call: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
        max_turns: int = _MAX_TURNS_DEFAULT,
        max_stagnant_attempts: int = _DEFAULT_MAX_STAGNANT_ATTEMPTS,
    ) -> None:
        self.workspace = workspace
        self.llm_call = llm_call
        self.codegraph_call = codegraph_call
        self.max_turns = max(1, int(max_turns))
        self.max_stagnant_attempts = max(1, int(max_stagnant_attempts))

    def run(self, task: OptimizationTask, *, mode: str = "arcade-improve") -> OptimizerRunResult:
        """Execute batched tool loop with immutable static prefix, 1-line cursor, read dedup, and stagnation guard."""
        # Immutable static prefix — never mutated across turns so KV-prefix cache stays hot (>=95%).
        messages: list[dict[str, str]] = [
            {"role": "system", "content": STATIC_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Mode: {mode}\nTask ID: {task.task_id}\nModule: {task.module}\n"
                    f"Summary: {task.summary}\nSeed query: {task.seed_query}"
                ),
            },
        ]
        read_dedup = ReadFileCacheDeduplicator()
        transcript: list[dict[str, Any]] = []
        turn1_codegraph = False
        total_calls = 0
        edits_applied = 0
        stagnant_streak = 0
        prev_sig = ""

        for turn in range(1, self.max_turns + 1):
            cursor = format_turn_cursor(
                turn=turn,
                max_turns=self.max_turns,
                edits_applied=edits_applied,
                max_files=50,
            )
            turn_messages = [*messages, {"role": "user", "content": cursor}]
            raw_reply = self.llm_call(turn_messages)
            parsed = _extract_json_object(raw_reply)
            if parsed is None:
                stagnant_streak += 1
                transcript.append({"turn": turn, "error": "invalid_json", "stagnant_streak": stagnant_streak})
                if stagnant_streak >= self.max_stagnant_attempts:
                    reason = f"Stagnation early-stop after {stagnant_streak} consecutive invalid JSON responses"
                    return OptimizerRunResult(
                        task_id=task.task_id,
                        succeeded=False,
                        turns_used=turn,
                        codegraph_called_turn1=turn1_codegraph,
                        tool_calls=total_calls,
                        reason=reason,
                        stagnated=True,
                        lesson=distill_lesson(task=task, succeeded=False, reason=reason),
                        transcript=transcript,
                    )
                messages.append({"role": "assistant", "content": raw_reply})
                messages.append(
                    {"role": "user", "content": "ERROR: Respond with a single valid JSON object."}
                )
                continue

            action = str(parsed.get("action", "")).strip().lower()
            if action == "finish":
                succeeded = bool(parsed.get("succeeded", False))
                summary = str(parsed.get("summary", "completed")).strip() or "completed"
                lesson = distill_lesson(task=task, succeeded=succeeded, reason=summary)
                return OptimizerRunResult(
                    task_id=task.task_id,
                    succeeded=succeeded,
                    turns_used=turn,
                    codegraph_called_turn1=turn1_codegraph,
                    tool_calls=total_calls,
                    reason=summary,
                    stagnated=False,
                    lesson=lesson,
                    transcript=transcript,
                )

            calls = parsed.get("calls")
            if not isinstance(calls, list) or not calls:
                stagnant_streak += 1
                transcript.append({"turn": turn, "error": "empty_calls", "stagnant_streak": stagnant_streak})
                if stagnant_streak >= self.max_stagnant_attempts:
                    reason = f"Stagnation early-stop after {stagnant_streak} empty/non-progressing turns"
                    return OptimizerRunResult(
                        task_id=task.task_id,
                        succeeded=False,
                        turns_used=turn,
                        codegraph_called_turn1=turn1_codegraph,
                        tool_calls=total_calls,
                        reason=reason,
                        stagnated=True,
                        lesson=distill_lesson(task=task, succeeded=False, reason=reason),
                        transcript=transcript,
                    )
                messages.append({"role": "assistant", "content": raw_reply})
                messages.append({"role": "user", "content": "ERROR: 'calls' must be a non-empty list."})
                continue

            results_out: list[dict[str, Any]] = []
            made_progress = False
            for call in calls:
                if not isinstance(call, dict):
                    continue
                name = str(call.get("name", "")).strip()
                args = call.get("args") if isinstance(call.get("args"), dict) else {}
                total_calls += 1
                if turn == 1 and name == "graph_blast_radius":
                    turn1_codegraph = True
                if name in _MUTATING_TOOLS and not turn1_codegraph:
                    results_out.append(
                        {
                            "name": name,
                            "ok": False,
                            "output": "Blocked: Turn-1 graph_blast_radius must run before mutating files.",
                        }
                    )
                    continue
                if name in CODEGRAPH_TOOLS:
                    if self.codegraph_call is None:
                        results_out.append(
                            {"name": name, "ok": False, "output": "rul-codegraph handler not attached"}
                        )
                    else:
                        cg_res = self.codegraph_call(name, args)
                        results_out.append({"name": name, "ok": True, "output": cg_res})
                        made_progress = True
                else:
                    res = self.workspace.dispatch(name, args)
                    output = res.message
                    target_path = str(args.get("path", "")).strip()
                    if res.ok and name == "read_file" and target_path:
                        output = read_dedup.process_read(target_path, output, turn=turn)
                        if not output.startswith("[cache-ref:"):
                            made_progress = True
                    elif res.ok and name in _MUTATING_TOOLS:
                        edits_applied += 1
                        made_progress = True
                        if target_path:
                            read_dedup.invalidate(target_path)
                    elif res.ok:
                        made_progress = True
                    results_out.append({"name": name, "ok": res.ok, "output": output})

            turn_sig = json.dumps(results_out, sort_keys=True, default=str)
            if not made_progress or turn_sig == prev_sig:
                stagnant_streak += 1
            else:
                stagnant_streak = 0
            prev_sig = turn_sig

            transcript.append({"turn": turn, "results": results_out, "stagnant_streak": stagnant_streak})
            if stagnant_streak >= self.max_stagnant_attempts:
                reason = f"Stagnation early-stop after {stagnant_streak} non-improving turns on {task.module}"
                return OptimizerRunResult(
                    task_id=task.task_id,
                    succeeded=False,
                    turns_used=turn,
                    codegraph_called_turn1=turn1_codegraph,
                    tool_calls=total_calls,
                    reason=reason,
                    stagnated=True,
                    lesson=distill_lesson(task=task, succeeded=False, reason=reason),
                    transcript=transcript,
                )
            messages.append({"role": "assistant", "content": raw_reply})
            messages.append({"role": "user", "content": json.dumps({"tool_results": results_out})})

        reason = f"Reached max_turns={self.max_turns} without finish action"
        return OptimizerRunResult(
            task_id=task.task_id,
            succeeded=False,
            turns_used=self.max_turns,
            codegraph_called_turn1=turn1_codegraph,
            tool_calls=total_calls,
            reason=reason,
            stagnated=False,
            lesson=distill_lesson(task=task, succeeded=False, reason=reason),
            transcript=transcript,
        )

    def run_with_rotation(
        self,
        tasks: list[OptimizationTask],
        *,
        mode: str = "arcade-improve",
        metrics_history: list[dict[str, Any]] | None = None,
        current_base_sha: str = "",
        cooldown_hours: float = _DEFAULT_COOLDOWN_HOURS,
    ) -> BatchOptimizationReport:
        """Rotate across candidate tasks, skipping cooled-down modules and rotating on stagnation."""
        attempted: list[OptimizerRunResult] = []
        skipped: list[str] = []
        history = metrics_history or []

        for task in tasks:
            if history and is_task_cooled_down(
                history,
                module=task.module,
                current_base_sha=current_base_sha,
                cooldown_hours=cooldown_hours,
            ):
                skipped.append(task.task_id)
                continue
            result = self.run(task, mode=mode)
            attempted.append(result)
            if result.succeeded:
                return BatchOptimizationReport(
                    mode=mode,
                    attempted_tasks=attempted,
                    skipped_cooled_down=skipped,
                    winning_task_id=task.task_id,
                    deliverable_kind="pr_ready",
                )

        return BatchOptimizationReport(
            mode=mode,
            attempted_tasks=attempted,
            skipped_cooled_down=skipped,
            winning_task_id=None,
            deliverable_kind="diagnosis",
        )
