#!/usr/bin/env bash
# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
# Links a local AIKitLLC/agent-spec checkout (AGENTSPEC_FORK_DIR) into .dogfood-venv
# and runs selfcheck / rebuild-and-rerun (gen N -> gen N+1 with fail-closed rollback).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="selfcheck"
FORK_DIR="${AGENTSPEC_FORK_DIR:-}"
MANIFEST_OUT="${REPO_ROOT}/triage-state/runtime-manifest.json"
RECEIPT_OUT=""
WRITE_STATE="false"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="$2"
      shift 2
      ;;
    --fork-dir)
      FORK_DIR="$2"
      shift 2
      ;;
    --manifest-out)
      MANIFEST_OUT="$2"
      shift 2
      ;;
    --receipt-out)
      RECEIPT_OUT="$2"
      shift 2
      ;;
    --write-state)
      WRITE_STATE="true"
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--mode link|selfcheck|rebuild-and-rerun|codegraph-improve] [--fork-dir <path>] [--manifest-out <path>] [--receipt-out <path>] [--write-state]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

VENV_DIR="${REPO_ROOT}/.dogfood-venv"
PYTHON_BIN="python3"

if [[ "$MODE" == "link" ]]; then
  if [[ -z "$FORK_DIR" || ! -d "$FORK_DIR/pyagentspec" ]]; then
    echo "ERROR: AGENTSPEC_FORK_DIR (or --fork-dir) must point to a AIKitLLC/agent-spec checkout containing pyagentspec/" >&2
    exit 1
  fi
  if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: 'uv' is required to create .dogfood-venv and install editable pyagentspec" >&2
    exit 1
  fi
  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    uv venv "${VENV_DIR}"
  fi
  uv pip install --python "${VENV_DIR}/bin/python" -e "${FORK_DIR}/pyagentspec"
  if [[ -d "${FORK_DIR}/tsagentspec" ]]; then
    echo "Detected tsagentspec/ at ${FORK_DIR}/tsagentspec (included in schema parity checks)"
  fi
  exit 0
fi

if [[ -x "${VENV_DIR}/bin/python" ]]; then
  PYTHON_BIN="${VENV_DIR}/bin/python"
fi

ARGS=(--mode "$MODE" --manifest-out "$MANIFEST_OUT")
if [[ -n "$FORK_DIR" ]]; then
  ARGS+=(--fork-dir "$FORK_DIR")
fi
if [[ -n "$RECEIPT_OUT" ]]; then
  ARGS+=(--receipt-out "$RECEIPT_OUT")
fi
if [[ "$WRITE_STATE" == "true" ]]; then
  ARGS+=(--write-state)
fi

exec "$PYTHON_BIN" -m agentspec_maintainer "${ARGS[@]}"
