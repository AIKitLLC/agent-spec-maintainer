# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Fork-only PR review and merge eligibility gatekeeper for `AIKitLLC/agent-spec`."""

from __future__ import annotations

from dataclasses import dataclass

from .gates import GATE_PY_TS_PARITY, GATE_SECURITY_BANDIT, GATE_SERDE

ALLOWED_FORK_REPO = "AIKitLLC/agent-spec"
FORBIDDEN_UPSTREAM_REPO = "oracle/agent-spec"
ALLOWED_BRANCH_PREFIXES = ("auto/arcade-", "auto/fix-")

VITAL_GATE_IDS: tuple[str, ...] = (
    "GATE-BUILD-TEST",
    "GATE-LINT-FORMAT",
    "GATE-ARCADE-L1-L2",
    "GATE-ARCADE-ATTEST",
    "GATE-REDTEAM-DOCTRINE",
    "GATE-DEFECT-PERSISTENCE-SYMMETRY",
    "GATE-DEFECT-MULTIPASS-GUARD",
    "GATE-DEFECT-EXCEPTION-CONTRACT",
    "GATE-DEFECT-OBSERVABILITY-TRAJECTORY",
    "GATE-RUL-CODEGRAPH",
    "GATE-DOGFOOD-SELFHOST",
    "GATE-SELF-REBUILD-RERUN",
)

EXTENDED_GATE_IDS: tuple[str, ...] = (
    "GATE-PUBLIC-API-COMPAT",
    "GATE-SUPPLYCHAIN-HYGIENE",
)

CUSTOM_GATE_IDS: tuple[str, ...] = (
    GATE_SERDE,
    GATE_PY_TS_PARITY,
    GATE_SECURITY_BANDIT,
)

ALL_REQUIRED_GATE_IDS: tuple[str, ...] = (
    *VITAL_GATE_IDS,
    *EXTENDED_GATE_IDS,
    *CUSTOM_GATE_IDS,
)

DEFAULT_MAX_FILES = 50
DEFAULT_MAX_CHANGED_LINES = 2000


@dataclass(frozen=True)
class ForkPrCandidate:
    """Candidate automated PR evaluated for fork-only merge eligibility."""

    repo: str
    pr_number: int
    head_ref: str
    head_sha: str
    changed_files: int
    changed_lines: int
    gate_results: dict[str, bool]
    all_ci_checks_green: bool
    is_draft: bool = False


@dataclass(frozen=True)
class ForkPrReviewDecision:
    """Deterministic audit verdict with explicit `<!-- osm-pr-audit:... -->` marker."""

    eligible_to_merge: bool
    status: str  # "APPROVED" | "BLOCKED"
    marker: str
    reasons: tuple[str, ...]


def review_fork_pr(
    candidate: ForkPrCandidate,
    *,
    max_files: int = DEFAULT_MAX_FILES,
    max_changed_lines: int = DEFAULT_MAX_CHANGED_LINES,
) -> ForkPrReviewDecision:
    """Strictly enforce fork-only targeting, branch prefixes, diff caps, and 17/17 gates."""
    short_sha = candidate.head_sha[:12] if candidate.head_sha else "unknown"
    reasons: list[str] = []

    if candidate.repo.lower() == FORBIDDEN_UPSTREAM_REPO.lower():
        reasons.append(f"Refusing upstream repo {candidate.repo}: upstream is strictly read-only")
    elif candidate.repo.lower() != ALLOWED_FORK_REPO.lower():
        reasons.append(f"Repo {candidate.repo} is not registered fork {ALLOWED_FORK_REPO}")

    if not any(candidate.head_ref.startswith(p) for p in ALLOWED_BRANCH_PREFIXES):
        reasons.append(
            f"Branch {candidate.head_ref!r} must start with one of {ALLOWED_BRANCH_PREFIXES}"
        )

    if candidate.is_draft:
        reasons.append("PR is still marked draft")

    if candidate.changed_files > max_files:
        reasons.append(f"Changed files {candidate.changed_files} exceeds max_files={max_files}")

    if candidate.changed_lines > max_changed_lines:
        reasons.append(
            f"Changed lines {candidate.changed_lines} exceeds max_changed_lines={max_changed_lines}"
        )

    if not candidate.all_ci_checks_green:
        reasons.append("Not all CI checks are green on exact head SHA")

    missing = [gid for gid in ALL_REQUIRED_GATE_IDS if gid not in candidate.gate_results]
    failed = [gid for gid in ALL_REQUIRED_GATE_IDS if candidate.gate_results.get(gid) is False]
    if missing:
        reasons.append(f"Missing required gate result(s): {', '.join(missing)}")
    if failed:
        reasons.append(f"Failed required gate(s): {', '.join(failed)}")

    if reasons:
        return ForkPrReviewDecision(
            eligible_to_merge=False,
            status="BLOCKED",
            marker=f"<!-- osm-pr-audit:{short_sha}:BLOCKED -->",
            reasons=tuple(reasons),
        )
    return ForkPrReviewDecision(
        eligible_to_merge=True,
        status="APPROVED",
        marker=f"<!-- osm-pr-audit:{short_sha}:APPROVED -->",
        reasons=(),
    )
