<!--
  AI-assisted draft disclosure: if an agent prepared or assisted this PR, state it explicitly.
  Every claim must map to verifiable evidence (test name, artifact field, schema record, or commit SHA).
  No LLM judge. See AGENTS.md.
-->

## 1. Seven Mandatory Axes

| Axis | Summary & Verifiable Evidence (test name, artifact field, SHA, or link) |
| --- | --- |
| **WHY** | |
| **SKY** | |
| **Goals** | |
| **Rules** | |
| **Gates** | |
| **Arch** | |
| **Sec** | |

## 2. Vital Gates, Extended Gates & Custom AgentSpec Gates

All **12 canonical Vital Gates**, **2 Extended Blocking Gates**, and **3 Custom AgentSpec Gates** must pass for `auto/arcade-*` or `auto/fix-*` fork auto-merge eligibility on `AIKitLLC/agent-spec`.

| Gate / Metric | Canonical ID | Before | After | Delta | Passed? | Evidence / Artifact Path |
| --- | --- | --- | --- | --- | --- | --- |
| 1. Build & Test | `GATE-BUILD-TEST` | | | | [ ] | |
| 2. Lint & Format | `GATE-LINT-FORMAT` | | | | [ ] | |
| 3. Arcade 2-Level (`L1` / `L2`) | `GATE-ARCADE-L1-L2` | | | | [ ] | |
| 4. ArcadeAttest | `GATE-ARCADE-ATTEST` | | | | [ ] | `decision-record.json` |
| 5. Redteam Doctrine | `GATE-REDTEAM-DOCTRINE` | | | | [ ] | `0 / 0 / 0 / 0` required |
| 6a. Persistence / Restore Symmetry | `GATE-DEFECT-PERSISTENCE-SYMMETRY` | | | | [ ] | |
| 6b. Multi-Pass / N+1 Query Guard | `GATE-DEFECT-MULTIPASS-GUARD` | | | | [ ] | |
| 6c. Exception Contract Consistency | `GATE-DEFECT-EXCEPTION-CONTRACT` | | | | [ ] | |
| 6d. Observability & Trajectory | `GATE-DEFECT-OBSERVABILITY-TRAJECTORY` | | | | [ ] | |
| 7. `rul-codegraph` MCP | `GATE-RUL-CODEGRAPH` | | | | [ ] | `triage-state/benchmarks/codegraph-receipt.json` |
| 8. Dogfood Self-Host | `GATE-DOGFOOD-SELFHOST` | | | | [ ] | `maintainer.yaml` |
| 9. Self-Rebuild & Re-Run | `GATE-SELF-REBUILD-RERUN` | | | | [ ] | `triage-state/runtime-manifest.json` |
| Ext. Public API Compat | `GATE-PUBLIC-API-COMPAT` | | | | [ ] | |
| Ext. Supply-Chain Hygiene | `GATE-SUPPLYCHAIN-HYGIENE` | | | | [ ] | |
| Custom: AgentSpec Serde Roundtrip | `GATE-CUSTOM-AGENTSPEC-SERDE-ROUNDTRIP` | | | | [ ] | |
| Custom: `pyagentspec <-> tsagentspec` Parity | `GATE-CUSTOM-AGENTSPEC-PY-TS-SCHEMA-PARITY` | | | | [ ] | |
| Custom: AST Bandit Security | `GATE-CUSTOM-AGENTSPEC-SECURITY-BANDIT` | | | | [ ] | |

## 3. 20-Vital Scorecard (Before -> After -> Delta)

| Vital / Aggregate | Before | After | Delta | Target |
| --- | ---: | ---: | ---: | --- |
| **Composite Score (`V01..V20`)** | | | | `>= baseline` |
| **KV-Prefix Cache (`V05`)** | | | | `>= 95.0%` |
| **CI Cache Hit (`V12`)** | | | | `>= 95.0%` |
| **Redteam Doctrine (`V17`)** | | | | `100.0` (no regress) |
| **Defect Invariants (`V18`)** | | | | `100.0` (no regress) |

- **Artifact:** `out/vitals.json` / `triage-state/vitals-baseline.json` (`python3 -m agentspec_maintainer.vitals_ratchet --enforce-ratchet`)

## 4. Merge & Upstream Governance Checklist

- [ ] **Fork-Only Auto-Merge**: Target is `AIKitLLC/agent-spec` (`auto/arcade-*` or `auto/fix-*`), NEVER `oracle/agent-spec`.
- [ ] **Upstream Protection**: Zero automated writes, PRs, issues, or comments sent to `oracle/agent-spec`.
- [ ] **Workflow Triggers**: `maintainer-loop.yml` uses manual `workflow_dispatch` only (no `schedule` / `cron`).
- [ ] **Secrets Hygiene**: Zero real secrets or literal secret-like prefixes committed.
- [ ] **No Fabricated Evidence**: Every claim maps to verifiable command/test output or commit SHA.
