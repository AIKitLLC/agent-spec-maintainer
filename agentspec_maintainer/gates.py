# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Custom gates for the standalone `agent-spec` self-dogfooding maintainer."""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path
from typing import Any

from rul_codegraph_mcp.ast_graph import DEFAULT_IGNORED_DIRS
from rul_codegraph_mcp.client import run_codegraph_session

from .spec import (
    build_maintainer_agent_spec,
    roundtrip_agent_spec,
    validate_agent_spec_document,
)

GATE_SERDE = "GATE-CUSTOM-AGENTSPEC-SERDE-ROUNDTRIP"
GATE_PY_TS_PARITY = "GATE-CUSTOM-AGENTSPEC-PY-TS-SCHEMA-PARITY"
GATE_SECURITY_BANDIT = "GATE-CUSTOM-AGENTSPEC-SECURITY-BANDIT"

_SECRET_ASSIGN_RE = re.compile(
    r"^(AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|ghs_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|xoxb-[A-Za-z0-9\-]{10,})$"
)
_SECRET_NAME_RE = re.compile(
    r"(API_KEY|SECRET_KEY|PASSWORD|ACCESS_TOKEN|PRIVATE_KEY)", re.IGNORECASE
)
_CORE_COMPONENT_TYPES = ("Agent", "ServerTool", "VllmConfig")

# Documented pre-existing upstream differences in oracle/agent-spec (89e49ed8);
# gate fails on ANY new parity drift outside these baseline entries.
_PY_SCHEMA_METADATA_FIELDS = frozenset(
    {"component_type", "min_agentspec_version", "max_agentspec_version"}
)
_KNOWN_PY_TS_DRIFT: dict[str, dict[str, frozenset[str]]] = {
    "VllmConfig": {
        "only_py": frozenset(
            {"api_provider", "ca_file", "cert_file", "key_file", "provider", "retry_policy"}
        ),
        "only_ts": frozenset(),
    },
    "Agent": {"only_py": frozenset(), "only_ts": frozenset()},
    "ServerTool": {"only_py": frozenset(), "only_ts": frozenset()},
}


def check_serde_roundtrip(generation: int = 0) -> dict[str, Any]:
    """Verify lossless AgentSpec serialize -> deserialize -> serialize byte equivalence."""
    spec_doc = build_maintainer_agent_spec(generation=generation)
    ok, detail, adapter = roundtrip_agent_spec(spec_doc)
    return {
        "id": GATE_SERDE,
        "passed": ok,
        "before": 0,
        "after": 0 if ok else 1,
        "delta": 0 if ok else 1,
        "backend": adapter.backend,
        "detail": detail,
    }


def _to_snake_case(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def _extract_py_component_fields(py_root: Path) -> dict[str, set[str]]:
    class_bases: dict[str, list[str]] = {}
    class_fields: dict[str, set[str]] = {}
    for path in sorted(py_root.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError, OSError):
            continue
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                bases: list[str] = []
                for base in node.bases:
                    if isinstance(base, ast.Name):
                        bases.append(base.id)
                    elif isinstance(base, ast.Attribute):
                        bases.append(base.attr)
                if node.name not in class_bases:
                    class_bases[node.name] = bases
                fields = class_fields.setdefault(node.name, set())
                for stmt in node.body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        fname = stmt.target.id
                        if not fname.startswith("_"):
                            fields.add(_to_snake_case(fname))

    def _collect(cls_name: str, seen: set[str]) -> set[str]:
        if cls_name in seen:
            return set()
        seen.add(cls_name)
        merged = set(class_fields.get(cls_name, set()))
        for base in class_bases.get(cls_name, []):
            merged.update(_collect(base, seen))
        return merged

    found: dict[str, set[str]] = {}
    for comp in _CORE_COMPONENT_TYPES:
        if comp in class_fields:
            collected = _collect(comp, set()) - _PY_SCHEMA_METADATA_FIELDS
            if collected:
                found[comp] = collected
    return found


def _extract_ts_component_fields(ts_root: Path) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    iface_re = re.compile(
        r"(?:export\s+)?(?:interface|class)\s+(Agent|ServerTool|VllmConfig)\b[^{]*\{([^}]*)\}",
        re.S,
    )
    factory_re = re.compile(
        r"export\s+function\s+create(Agent|ServerTool|VllmConfig)\s*\(\s*opts\s*:\s*\{([^}]*)\}",
        re.S,
    )
    field_re = re.compile(r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)\??\s*:", re.M)
    for ext in ("*.ts", "*.tsx"):
        for path in sorted(ts_root.rglob(ext)):
            try:
                text = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for pattern in (iface_re, factory_re):
                for match in pattern.finditer(text):
                    name, body = match.group(1), match.group(2)
                    fields = {_to_snake_case(m.group(1)) for m in field_re.finditer(body)}
                    fields.discard("component_type")
                    if fields:
                        found.setdefault(name, set()).update(fields)
    return found


def check_py_ts_schema_parity(fork_dir: str | Path | None = None) -> dict[str, Any]:
    """Check `pyagentspec/` <-> `tsagentspec/` parity when fork dir exists, else offline."""
    spec_doc = build_maintainer_agent_spec()
    schema_errors = validate_agent_spec_document(spec_doc)
    if fork_dir and Path(fork_dir).is_dir():
        froot = Path(fork_dir)
        py_dir = froot / "pyagentspec" / "src"
        ts_dir = froot / "tsagentspec" / "src"
        if py_dir.is_dir() and ts_dir.is_dir():
            py_fields = _extract_py_component_fields(py_dir)
            ts_fields = _extract_ts_component_fields(ts_dir)
            new_drift: dict[str, dict[str, list[str]]] = {}
            baseline_drift: dict[str, dict[str, list[str]]] = {}
            for comp in sorted(set(py_fields) & set(ts_fields)):
                only_py = py_fields[comp] - ts_fields[comp]
                only_ts = ts_fields[comp] - py_fields[comp]
                known = _KNOWN_PY_TS_DRIFT.get(comp, {})
                unexpected_py = sorted(only_py - known.get("only_py", frozenset()))
                unexpected_ts = sorted(only_ts - known.get("only_ts", frozenset()))
                if only_py or only_ts:
                    baseline_drift[comp] = {
                        "only_py": sorted(only_py),
                        "only_ts": sorted(only_ts),
                    }
                if unexpected_py or unexpected_ts:
                    new_drift[comp] = {"only_py": unexpected_py, "only_ts": unexpected_ts}
            passed = not schema_errors and not new_drift
            return {
                "id": GATE_PY_TS_PARITY,
                "passed": passed,
                "before": len(baseline_drift),
                "after": len(schema_errors) + len(new_drift),
                "delta": len(schema_errors) + len(new_drift),
                "detail": (
                    f"components={sorted(set(py_fields) & set(ts_fields))}; "
                    f"schema_errors={schema_errors}; new_drift={new_drift}; "
                    f"known_baseline={baseline_drift}"
                ),
            }
    passed = len(schema_errors) == 0
    return {
        "id": GATE_PY_TS_PARITY,
        "passed": passed,
        "before": 0,
        "after": len(schema_errors),
        "delta": len(schema_errors),
        "detail": (
            "offline AgentSpec schema contract valid (fork dir absent)"
            if passed
            else f"schema_errors={schema_errors}"
        ),
    }


def scan_file_security(py_file: Path) -> list[str]:
    """Scan a single Python source file for banned AST calls/kwargs and hardcoded secrets."""
    findings: list[str] = []
    source = py_file.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_file))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
                findings.append(f"{py_file.name}:{node.lineno}: banned call `{node.func.id}()`")
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("system", "popen"):
                if isinstance(node.func.value, ast.Name) and node.func.value.id == "os":
                    findings.append(
                        f"{py_file.name}:{node.lineno}: banned call `os.{node.func.attr}()`"
                    )
            for kw in node.keywords:
                if (
                    kw.arg == "shell"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    findings.append(f"{py_file.name}:{node.lineno}: banned `shell=True`")
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            if isinstance(node.value.value, str):
                val = node.value.value.strip()
                if _SECRET_ASSIGN_RE.match(val):
                    findings.append(f"{py_file.name}:{node.lineno}: hardcoded secret-like token")
                else:
                    for tgt in node.targets:
                        if (
                            isinstance(tgt, ast.Name)
                            and _SECRET_NAME_RE.search(tgt.id)
                            and len(val) >= 12
                        ):
                            findings.append(
                                f"{py_file.name}:{node.lineno}: hardcoded secret `{tgt.id}`"
                            )
    return findings


def check_security_bandit(
    source_root: str | Path,
    *,
    mcp_bin: str | Path | None = None,
    receipt_out: str | Path | None = None,
    hops: int = 2,
    max_blast_radius_nodes: int = 800,
    baseline_runtime_cycles: int = 0,
) -> dict[str, Any]:
    """AST security gate banning `eval`, `exec`, `os.system`, `os.popen`, `shell=True`, and secrets."""
    root = Path(source_root).resolve()
    findings: list[str] = []
    ignored = set(DEFAULT_IGNORED_DIRS) | {"tests"}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in ignored)
        for fname in sorted(filenames):
            if fname.endswith(".py"):
                findings.extend(scan_file_security(Path(dirpath) / fname))

    receipt: dict[str, Any] | None = None
    if mcp_bin and Path(os.path.expanduser(str(mcp_bin))).is_file():
        receipt = run_codegraph_session(
            project="agent-spec",
            source_root=root,
            binary_path=mcp_bin,
            seed_queries=[
                "AgentSpecSerializer AgentSpecDeserializer roundtrip",
                "pyagentspec tsagentspec component schema parity",
                "bandit security eval exec shell",
            ],
            lookup_symbols=(
                ["Agent", "AgentSpecSerializer"]
                if (root / "pyagentspec").is_dir()
                else ["build_maintainer_agent_spec", "roundtrip_agent_spec"]
            ),
            k=5,
            hops=hops,
            max_blast_radius_nodes=max_blast_radius_nodes,
            min_codegraph_calls=2,
            baseline_runtime_cycles=baseline_runtime_cycles,
            receipt_out=receipt_out,
        )

    passed = len(findings) == 0
    return {
        "id": GATE_SECURITY_BANDIT,
        "passed": passed,
        "before": 0,
        "after": len(findings),
        "delta": len(findings),
        "detail": "0 AST security findings" if not findings else "; ".join(findings[:5]),
        **({"codegraph_receipt": receipt} if receipt is not None else {}),
    }


def run_custom_gate(
    gate_id: str,
    *,
    source_root: str | Path,
    fork_dir: str | Path | None = None,
    mcp_bin: str | Path | None = None,
    receipt_out: str | Path | None = None,
    generation: int = 0,
    hops: int = 2,
    max_blast_radius_nodes: int = 800,
    baseline_runtime_cycles: int = 0,
) -> dict[str, Any]:
    if gate_id == GATE_SERDE:
        return check_serde_roundtrip(generation=generation)
    if gate_id == GATE_PY_TS_PARITY:
        return check_py_ts_schema_parity(fork_dir=fork_dir)
    if gate_id == GATE_SECURITY_BANDIT:
        return check_security_bandit(
            source_root,
            mcp_bin=mcp_bin,
            receipt_out=receipt_out,
            hops=hops,
            max_blast_radius_nodes=max_blast_radius_nodes,
            baseline_runtime_cycles=baseline_runtime_cycles,
        )
    raise ValueError(f"Unknown agent-spec custom gate: {gate_id}")


def evaluate_all_gates(
    *,
    source_root: str | Path,
    fork_dir: str | Path | None = None,
    mcp_bin: str | Path | None = None,
    receipt_out: str | Path | None = None,
    generation: int = 0,
    hops: int = 2,
    max_blast_radius_nodes: int = 800,
    baseline_runtime_cycles: int = 0,
) -> list[dict[str, Any]]:
    return [
        check_serde_roundtrip(generation=generation),
        check_py_ts_schema_parity(fork_dir=fork_dir),
        check_security_bandit(
            source_root,
            mcp_bin=mcp_bin,
            receipt_out=receipt_out,
            hops=hops,
            max_blast_radius_nodes=max_blast_radius_nodes,
            baseline_runtime_cycles=baseline_runtime_cycles,
        ),
    ]
