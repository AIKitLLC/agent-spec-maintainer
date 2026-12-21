# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Stdlib-only `rul-codegraph` MCP client, AST graph, Meta Muse LLM client, and rebuild helpers."""

from .ast_graph import PythonCodeGraph, analyze_python_tree, detect_runtime_cycles
from .client import RuliteMcpClient, RuliteMcpError, run_codegraph_session, scrub_environment
from .meta_llm import (
    DEFAULT_META_API_KEY_ENVS,
    DEFAULT_META_BASE_URL,
    DEFAULT_META_MAX_OUTPUT_TOKENS,
    DEFAULT_META_MODEL,
    DEFAULT_META_MODEL_CHAIN,
    DEFAULT_META_MODELS_ENV,
    DEFAULT_META_PROVIDER,
    FallbackLlmClient,
    MetaCompletionResult,
    MetaLlmConfig,
    MetaLlmError,
    MetaMuseLlmClient,
    build_chat_completion_payload,
    resolve_meta_llm_config,
)
from .self_rebuild import (
    DriftReport,
    RebuildResult,
    compute_tree_sha256,
    detect_drift,
    install_fork_into_venv,
    load_manifest,
    run_rebuild_and_rerun,
    save_manifest,
)
from .yaml_lite import load_yaml_file

__all__ = [
    "DEFAULT_META_API_KEY_ENVS",
    "DEFAULT_META_BASE_URL",
    "DEFAULT_META_MAX_OUTPUT_TOKENS",
    "DEFAULT_META_MODEL",
    "DEFAULT_META_MODEL_CHAIN",
    "DEFAULT_META_MODELS_ENV",
    "DEFAULT_META_PROVIDER",
    "DriftReport",
    "FallbackLlmClient",
    "MetaCompletionResult",
    "MetaLlmConfig",
    "MetaLlmError",
    "MetaMuseLlmClient",
    "PythonCodeGraph",
    "RebuildResult",
    "RuliteMcpClient",
    "RuliteMcpError",
    "analyze_python_tree",
    "build_chat_completion_payload",
    "compute_tree_sha256",
    "detect_drift",
    "detect_runtime_cycles",
    "install_fork_into_venv",
    "load_manifest",
    "load_yaml_file",
    "resolve_meta_llm_config",
    "run_codegraph_session",
    "run_rebuild_and_rerun",
    "save_manifest",
    "scrub_environment",
]
