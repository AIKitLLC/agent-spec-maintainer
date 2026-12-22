# agent-spec-maintainer

Autonomous, self-dogfooding Python 3.12 maintainer for [`oracle/agent-spec`](https://github.com/oracle/agent-spec) (fork: `AIKitLLC/agent-spec`, upstream strictly read-only).

Registered in the central hub [`AIKitLLC/oss-maintainer-agent`](https://github.com/AIKitLLC/oss-maintainer-agent).

## Architecture

- **Declarative `AgentSpec` self-host (`agentspec_maintainer/spec.py`)**: Models the maintainer as an Oracle `AgentSpec` (`component_type: "Agent"`) with `{{task_prompt}}` template binding, DeepSeek Flash `llm_config` (`deepseek-flash` on `https://api.deepseek.com/v1`), dynamic `pyagentspec` adapter detection, and byte-equivalent roundtrip verification.
- **Sandboxed coding workspace (`agentspec_maintainer/workspace_tools.py`)**: `list_files`, `search_code`, `read_file`, `edit_file`, `create_file`, `delete_file`, `move_file`, `revert_file`, `git_diff_summary` with path jailing, diff caps (`15f / 400L` default, `35f / 2000L` hard max), `git status --porcelain -uall` line counting, AST Bandit security guard (`eval`/`exec`/`os.system`/`os.popen`/`shell=True`/secrets banned), and `pyagentspec <-> tsagentspec` schema parity checker.
- **`rul-codegraph` MCP client (`rul_codegraph_mcp/client.py`)**: Stdlib stdio JSON-RPC 2.0 client (`lang="python"`, mandatory Turn-1 `graph_blast_radius`, `graph_lookup`, `semantic_search` / `doc_search`, secret env scrubbing, `codegraph-receipt.json`).
- **DeepSeek Flash LLM client (`rul_codegraph_mcp/deepseek_llm.py`)**: OpenAI-compatible `POST https://api.deepseek.com/v1/chat/completions`, `deepseek-flash` (`OSM_DEEPSEEK_MODELS` / `DEEPSEEK_MODEL`), `DEEPSEEK_API_KEY`, `max_tokens: 262144`, omitting `response_format`, plus OpenRouter `:free` and Gemini fallback.
- **Autonomous optimizer (`agentspec_maintainer/optimizer_agent.py`)**: Batched JSON tool loop with Turn-1 code-graph enforcement, package-subtree cooldown, and Reflector lesson distillation.
- **Fork PR reviewer (`agentspec_maintainer/fork_pr_reviewer.py`)**: Fork-only (`AIKitLLC/agent-spec`, `auto/arcade-*` / `auto/fix-*`) gate evaluation requiring 12 Vital + 2 Extended + 3 Custom gates green before merge eligibility. Never touches upstream.
- **Inbound stdio MCP server (`agentspec_maintainer/osm_mcp_server.py`)**: Exposes all 6 `osm.*` tools (`osm.list_pairs`, `osm.detect_drift`, `osm.run_dogfood_selfcheck`, `osm.self_rebuild_rerun`, `osm.cross_compare`, `osm.query_lessons`).
- **Self-rebuild lifecycle (`scripts/link-fork-agent-spec.sh`, `rul_codegraph_mcp/self_rebuild.py`)**: Detects drift on `AGENTSPEC_FORK_DIR`, installs editable `pyagentspec` / validates `tsagentspec`, advances `gen N -> gen N+1`, re-runs all gates, and rolls back fail-closed on failure.

## Quickstart

```bash
# Run full unit test suite (stdlib only, zero external deps)
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v

# Run selfcheck
PYTHONDONTWRITEBYTECODE=1 python3 -m agentspec_maintainer --mode selfcheck

# Link a local fork checkout and run rebuild-and-rerun
AGENTSPEC_FORK_DIR=/path/to/agent-spec bash scripts/link-fork-agent-spec.sh --mode rebuild-and-rerun

# Start inbound stdio MCP server
PYTHONDONTWRITEBYTECODE=1 python3 -m agentspec_maintainer.osm_mcp_server
```

## License

Apache License 2.0 — Copyright 2026 AI Kit LLC.
