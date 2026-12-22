# AGENTS.md — AIKitLLC/agent-spec-maintainer

Hard invariants for agents working in this repository.

## 1. Repository Role & Upstream Safety

- **Maintainer repo:** `AIKitLLC/agent-spec-maintainer` (central hub registry: `AIKitLLC/oss-maintainer-agent`).
- **Target fork (writes allowed only on `auto/arcade-*` / `auto/fix-*` after all gates pass):** `AIKitLLC/agent-spec`.
- **Upstream (`oracle/agent-spec`):** **100% READ-ONLY** (`upstream_automation: false`). Never open PRs, post comments, push branches, or send automated writes upstream without explicit owner (`tuannx`) approval and DCO sign-off.
- **No unapproved schedules:** `.github/workflows/maintainer-loop.yml` is manual `workflow_dispatch` only — zero `cron` / `schedule` triggers.

## 2. Declarative Dogfooding & Code-Graph Discipline

- Represent the maintainer itself as a declarative Oracle `AgentSpec` (`agentspec_maintainer/spec.py`) with `{{task_prompt}}` template binding and byte-equivalent `serialize -> deserialize -> serialize` roundtrip.
- Run mandatory Turn-1 `rul-codegraph` blast radius (`lang="python"`, `k=5`, `hops=2`) via `rul_codegraph_mcp/client.py` before proposing edits, emitting `codegraph-receipt.json`.
- Enforce sandboxed workspace editing (`agentspec_maintainer/workspace_tools.py`): path jailing, diff caps (`15f / 400L` default, `35f / 2000L` hard max), accurate `git status --porcelain -uall` counting, AST Bandit security guard, and `pyagentspec <-> tsagentspec` schema parity.
- Keep zero runtime import cycles (`TYPE_CHECKING` imports excluded).

## 3. Unified Default LLM & Secrets Hygiene

- Primary provider: **DeepSeek Flash (`deepseek`)**, `https://api.deepseek.com/v1` (override: `OSM_DEEPSEEK_BASE_URL` / `DEEPSEEK_BASE_URL`), model chain `["deepseek-flash"]`, env key `DEEPSEEK_API_KEY`, model overrides `OSM_DEEPSEEK_MODELS` / `OSM_DEEPSEEK_MODEL` / `DEEPSEEK_MODEL`, `max_tokens: 262144`, strictly omitting `response_format`.
- Fallback providers: OpenRouter `:free` (`OPENROUTER_API_KEY`) and Gemini (`GOOGLE_API_KEY` / `GEMINI_API_KEY`).
- Scrub all secret-like env vars before spawning `rulite-mcp` subprocesses. Never commit real secrets or literal token prefixes in code or tests.

## 4. Gates & Local Verification

- All **12 Vital Gates** + **2 Extended Gates** + **3 Custom AgentSpec Gates** (`GATE-CUSTOM-AGENTSPEC-SERDE-ROUNDTRIP`, `GATE-CUSTOM-AGENTSPEC-PY-TS-SCHEMA-PARITY`, `GATE-CUSTOM-AGENTSPEC-SECURITY-BANDIT`) must pass before any fork PR auto-merge.
- Run locally:
  ```bash
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
  python3 -m compileall -q agentspec_maintainer rul_codegraph_mcp
  PYTHONDONTWRITEBYTECODE=1 python3 -m agentspec_maintainer --mode selfcheck
  ```
- State lives on the orphan `triage-state` branch (`metrics.jsonl`, `lessons.json`, `xref-index.json`, `runtime-manifest.json`).
- Pull requests fill `.github/PULL_REQUEST_TEMPLATE.md` and are never left in draft.
