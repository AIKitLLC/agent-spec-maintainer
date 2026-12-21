# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Stdlib-only DeepSeek Flash (`deepseek-flash`) client with KV-prefix cache routing & fallbacks."""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Mapping

DEFAULT_DEEPSEEK_PROVIDER = "deepseek"
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"
DEFAULT_DEEPSEEK_MODEL_CHAIN = ("deepseek-flash",)
DEFAULT_DEEPSEEK_API_KEY_ENVS = ("DEEPSEEK_API_KEY",)
DEFAULT_DEEPSEEK_MODELS_ENV = "OSM_DEEPSEEK_MODELS"
DEFAULT_DEEPSEEK_MAX_OUTPUT_TOKENS = 262_144
DEFAULT_DEEPSEEK_CACHE_ROUTING_KEY = "osm-agent-spec"

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "openrouter/free"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class DeepSeekLlmError(RuntimeError):
    """Raised when DeepSeek Flash config is invalid or all configured providers fail."""


@dataclass(frozen=True)
class PromptCacheUsage:
    """Normalized prompt/KV-cache token telemetry across DeepSeek, OpenAI, and Gemini."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    prompt_cache_hit_tokens: int = 0
    prompt_cache_miss_tokens: int = 0
    cached_tokens: int = 0

    @property
    def effective_hit_tokens(self) -> int:
        return max(self.prompt_cache_hit_tokens, self.cached_tokens)

    @property
    def hit_rate_pct(self) -> float:
        hits = self.effective_hit_tokens
        total = self.prompt_tokens if self.prompt_tokens > 0 else (hits + self.prompt_cache_miss_tokens)
        if total <= 0:
            return 0.0
        return round((min(hits, total) / total) * 100.0, 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "prompt_cache_hit_tokens": self.prompt_cache_hit_tokens,
            "prompt_cache_miss_tokens": self.prompt_cache_miss_tokens,
            "cached_tokens": self.cached_tokens,
            "hit_rate_pct": self.hit_rate_pct,
        }


def parse_prompt_cache_usage(parsed: Mapping[str, Any]) -> PromptCacheUsage:
    """Parse DeepSeek `usage.prompt_cache_*_tokens` and `prompt_tokens_details.cached_tokens`."""
    usage = parsed.get("usage")
    if not isinstance(usage, Mapping):
        return PromptCacheUsage()
    details = usage.get("prompt_tokens_details")
    cached_from_details = 0
    if isinstance(details, Mapping):
        cached_from_details = int(details.get("cached_tokens") or 0)
    hit = int(usage.get("prompt_cache_hit_tokens") or 0)
    miss = int(usage.get("prompt_cache_miss_tokens") or 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    return PromptCacheUsage(
        prompt_tokens=max(0, prompt_tokens),
        completion_tokens=max(0, completion_tokens),
        prompt_cache_hit_tokens=max(0, hit),
        prompt_cache_miss_tokens=max(0, miss),
        cached_tokens=max(0, cached_from_details),
    )


def format_turn_cursor(
    *,
    turn: int,
    max_turns: int,
    edits_applied: int = 0,
    max_files: int = 15,
    flags: str = "",
) -> str:
    """Render a compact 1-line dynamic turn cursor to keep the uncached prompt tail tiny."""
    base = f"Turn {turn}/{max_turns} | edits={edits_applied}/{max_files}"
    return f"{base} | {flags}" if flags.strip() else base


class ReadFileCacheDeduplicator:
    """Deduplicates unchanged `read_file` observations to `[cache-ref: <path> unchanged since Turn K]`."""

    def __init__(self) -> None:
        self._seen: dict[str, tuple[str, int]] = {}
        self.dedup_hits: int = 0
        self.saved_chars: int = 0

    @staticmethod
    def _digest(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def process_read(self, path: str, content: str, turn: int) -> str:
        """Return compact cache-ref pointer if `path` content is unchanged since an earlier turn."""
        norm_path = path.strip()
        digest = self._digest(content)
        prior = self._seen.get(norm_path)
        if prior is not None and prior[0] == digest:
            ref = f"[cache-ref: {norm_path} unchanged since Turn {prior[1]}]"
            self.dedup_hits += 1
            self.saved_chars += max(0, len(content) - len(ref))
            return ref
        self._seen[norm_path] = (digest, int(turn))
        return content

    def invalidate(self, path: str) -> None:
        """Drop cached digest when a file is mutated or deleted."""
        self._seen.pop(path.strip(), None)


def _validate_base_url(raw_url: str, label: str = "DeepSeek") -> str:
    url = raw_url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "https" and parsed.hostname:
        return url
    if parsed.scheme == "http" and parsed.hostname in _LOOPBACK_HOSTS:
        return url
    raise DeepSeekLlmError(f"{label} base_url must use https:// or loopback http:// (got {raw_url!r})")


def _resolve_api_key(
    env: Mapping[str, str], keys: tuple[str, ...] = DEFAULT_DEEPSEEK_API_KEY_ENVS
) -> tuple[str | None, str | None]:
    for key_name in keys:
        val = env.get(key_name, "").strip()
        if val:
            return val, key_name
    return None, None


def _resolve_model_chain(env: Mapping[str, str]) -> tuple[str, ...]:
    raw = (
        env.get(DEFAULT_DEEPSEEK_MODELS_ENV, "").strip()
        or env.get("OSM_DEEPSEEK_MODEL", "").strip()
        or env.get("DEEPSEEK_MODEL", "").strip()
    )
    if not raw:
        return DEFAULT_DEEPSEEK_MODEL_CHAIN
    models = tuple(dict.fromkeys(m.strip() for m in raw.split(",") if m.strip()))
    return models if models else DEFAULT_DEEPSEEK_MODEL_CHAIN


@dataclass(frozen=True)
class DeepSeekLlmConfig:
    """Resolved DeepSeek Flash runtime configuration."""

    provider: str = DEFAULT_DEEPSEEK_PROVIDER
    base_url: str = DEFAULT_DEEPSEEK_BASE_URL
    default_model: str = DEFAULT_DEEPSEEK_MODEL
    model_chain: tuple[str, ...] = DEFAULT_DEEPSEEK_MODEL_CHAIN
    api_key_envs: tuple[str, ...] = DEFAULT_DEEPSEEK_API_KEY_ENVS
    models_env: str = DEFAULT_DEEPSEEK_MODELS_ENV
    max_output_tokens: int = DEFAULT_DEEPSEEK_MAX_OUTPUT_TOKENS
    cache_routing_key: str = DEFAULT_DEEPSEEK_CACHE_ROUTING_KEY
    omit_json_object_response_format: bool = True
    api_key_configured: bool = False
    api_key_env_used: str | None = None

    def to_summary(self) -> dict[str, Any]:
        """Return a non-secret configuration summary safe for logs and JSON receipts."""
        return {
            "provider": self.provider,
            "base_url": self.base_url,
            "default_model": self.default_model,
            "model_chain": list(self.model_chain),
            "api_key_envs": list(self.api_key_envs),
            "models_env": self.models_env,
            "max_output_tokens": self.max_output_tokens,
            "cache_routing_key": self.cache_routing_key,
            "omit_json_object_response_format": self.omit_json_object_response_format,
            "api_key_configured": self.api_key_configured,
            "api_key_env_used": self.api_key_env_used,
        }


@dataclass(frozen=True)
class DeepSeekCompletionResult:
    """Completion response from the first succeeding provider/model in the chain."""

    model: str
    content: str
    attempts: int
    provider: str = DEFAULT_DEEPSEEK_PROVIDER
    usage: PromptCacheUsage = field(default_factory=PromptCacheUsage)


def resolve_deepseek_llm_config(env: Mapping[str, str] | None = None) -> DeepSeekLlmConfig:
    """Resolve DeepSeek Flash config from `env` (default `os.environ`) without exposing secrets."""
    source = os.environ if env is None else env
    raw_base = (
        source.get("OSM_DEEPSEEK_BASE_URL", "").strip()
        or source.get("DEEPSEEK_BASE_URL", "").strip()
        or DEFAULT_DEEPSEEK_BASE_URL
    )
    base_url = _validate_base_url(raw_base)
    model_chain = _resolve_model_chain(source)
    api_key, key_env = _resolve_api_key(source)
    routing_key = source.get("OSM_DEEPSEEK_USER_ID", "").strip() or DEFAULT_DEEPSEEK_CACHE_ROUTING_KEY
    return DeepSeekLlmConfig(
        provider=DEFAULT_DEEPSEEK_PROVIDER,
        base_url=base_url,
        default_model=model_chain[0],
        model_chain=model_chain,
        api_key_envs=DEFAULT_DEEPSEEK_API_KEY_ENVS,
        models_env=DEFAULT_DEEPSEEK_MODELS_ENV,
        max_output_tokens=DEFAULT_DEEPSEEK_MAX_OUTPUT_TOKENS,
        cache_routing_key=routing_key,
        omit_json_object_response_format=True,
        api_key_configured=api_key is not None,
        api_key_env_used=key_env,
    )


def build_chat_completion_payload(
    *,
    model: str,
    messages: list[dict[str, str]],
    max_output_tokens: int = DEFAULT_DEEPSEEK_MAX_OUTPUT_TOKENS,
    temperature: float | None = None,
    cache_routing_key: str | None = DEFAULT_DEEPSEEK_CACHE_ROUTING_KEY,
) -> dict[str, Any]:
    """Build DeepSeek OpenAI-compatible payload with `user_id` KV routing and no `response_format`."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_output_tokens),
    }
    if cache_routing_key and cache_routing_key.strip():
        payload["user_id"] = cache_routing_key.strip()
    if temperature is not None:
        payload["temperature"] = float(temperature)
    return payload


def _post_openai_chat(
    *,
    endpoint: str,
    api_key: str,
    payload: dict[str, Any],
    timeout_sec: float,
    extra_headers: dict[str, str] | None = None,
) -> tuple[str, PromptCacheUsage]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw = resp.read().decode("utf-8")
    parsed = json.loads(raw)
    choices = parsed.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise DeepSeekLlmError(f"Empty choices returned by {payload.get('model')!r}")
    content = str((choices[0].get("message") or {}).get("content", ""))
    return content, parse_prompt_cache_usage(parsed)


class DeepSeekFlashLlmClient:
    """Zero-dependency DeepSeek Flash (`deepseek-flash`) client with KV-prefix cache routing."""

    def __init__(
        self,
        *,
        env: Mapping[str, str] | None = None,
        timeout_sec: float = 60.0,
    ) -> None:
        self._env = dict(os.environ if env is None else env)
        self.config = resolve_deepseek_llm_config(self._env)
        self.timeout_sec = max(1.0, float(timeout_sec))

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        cache_routing_key: str | None = None,
    ) -> DeepSeekCompletionResult:
        """POST `<base_url>/chat/completions`, falling back across `config.model_chain`."""
        api_key, _ = _resolve_api_key(self._env)
        if not api_key:
            raise DeepSeekLlmError("Missing DeepSeek API key; set DEEPSEEK_API_KEY.")

        routing = cache_routing_key if cache_routing_key is not None else self.config.cache_routing_key
        endpoint = f"{self.config.base_url}/chat/completions"
        errors: list[str] = []
        for idx, model in enumerate(self.config.model_chain, start=1):
            payload = build_chat_completion_payload(
                model=model,
                messages=messages,
                max_output_tokens=self.config.max_output_tokens,
                temperature=temperature,
                cache_routing_key=routing,
            )
            try:
                content, usage = _post_openai_chat(
                    endpoint=endpoint,
                    api_key=api_key,
                    payload=payload,
                    timeout_sec=self.timeout_sec,
                )
                return DeepSeekCompletionResult(
                    model=model,
                    content=content,
                    attempts=idx,
                    provider=DEFAULT_DEEPSEEK_PROVIDER,
                    usage=usage,
                )
            except urllib.error.HTTPError as exc:
                errors.append(f"{model}: HTTP {exc.code}")
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, DeepSeekLlmError) as exc:
                errors.append(f"{model}: {type(exc).__name__}")

        raise DeepSeekLlmError("All DeepSeek Flash models failed: " + "; ".join(errors))


class FallbackLlmClient:
    """Unified provider chain: DeepSeek Flash (`deepseek-flash`) -> OpenRouter :free -> Gemini."""

    def __init__(
        self,
        *,
        env: Mapping[str, str] | None = None,
        timeout_sec: float = 60.0,
    ) -> None:
        self._env = dict(os.environ if env is None else env)
        self.deepseek_client = DeepSeekFlashLlmClient(env=self._env, timeout_sec=timeout_sec)
        self.timeout_sec = max(1.0, float(timeout_sec))

    def configured_providers(self) -> list[str]:
        """Return ordered provider names that have credentials configured in `env`."""
        providers: list[str] = []
        if _resolve_api_key(self._env, DEFAULT_DEEPSEEK_API_KEY_ENVS)[0]:
            providers.append(DEFAULT_DEEPSEEK_PROVIDER)
        if _resolve_api_key(self._env, ("OPENROUTER_API_KEY",))[0]:
            providers.append("openrouter-free")
        if _resolve_api_key(self._env, ("GOOGLE_API_KEY", "GEMINI_API_KEY"))[0]:
            providers.append("google-gemini-free")
        return providers

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        cache_routing_key: str | None = None,
    ) -> DeepSeekCompletionResult:
        errors: list[str] = []
        total_attempts = 0

        if _resolve_api_key(self._env, DEFAULT_DEEPSEEK_API_KEY_ENVS)[0]:
            try:
                return self.deepseek_client.chat_completion(
                    messages,
                    temperature=temperature,
                    cache_routing_key=cache_routing_key,
                )
            except DeepSeekLlmError as exc:
                errors.append(str(exc))
                total_attempts += len(self.deepseek_client.config.model_chain)

        or_key, _ = _resolve_api_key(self._env, ("OPENROUTER_API_KEY",))
        if or_key:
            model = self._env.get("OSM_OPENROUTER_MODEL", "").strip() or DEFAULT_OPENROUTER_MODEL
            if model != DEFAULT_OPENROUTER_MODEL and not model.endswith(":free"):
                raise DeepSeekLlmError(f"OpenRouter fallback only allows free models (got {model!r})")
            raw_base = self._env.get("OSM_OPENROUTER_BASE_URL", "").strip() or DEFAULT_OPENROUTER_BASE_URL
            base = _validate_base_url(raw_base, label="OpenRouter")
            total_attempts += 1
            try:
                content, usage = _post_openai_chat(
                    endpoint=f"{base}/chat/completions",
                    api_key=or_key,
                    payload={
                        "model": model,
                        "messages": messages,
                        "max_tokens": 4096,
                        **({"temperature": float(temperature)} if temperature is not None else {}),
                    },
                    timeout_sec=self.timeout_sec,
                    extra_headers={"X-Title": "agent-spec-maintainer"},
                )
                return DeepSeekCompletionResult(
                    model=model,
                    content=content,
                    attempts=total_attempts,
                    provider="openrouter-free",
                    usage=usage,
                )
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError, DeepSeekLlmError) as exc:
                errors.append(f"openrouter-free: {type(exc).__name__}")

        gem_key, _ = _resolve_api_key(self._env, ("GOOGLE_API_KEY", "GEMINI_API_KEY"))
        if gem_key:
            model = self._env.get("OSM_GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
            raw_base = self._env.get("OSM_GEMINI_BASE_URL", "").strip() or DEFAULT_GEMINI_BASE_URL
            base = _validate_base_url(raw_base, label="Gemini")
            total_attempts += 1
            system_text = "\n".join(m["content"] for m in messages if m.get("role") == "system")
            user_text = "\n".join(m["content"] for m in messages if m.get("role") != "system")
            gen_cfg: dict[str, Any] = {"maxOutputTokens": 4096}
            if temperature is not None:
                gen_cfg["temperature"] = float(temperature)
            payload: dict[str, Any] = {
                "contents": [{"role": "user", "parts": [{"text": user_text or "ok"}]}],
                "generationConfig": gen_cfg,
            }
            if system_text:
                payload["systemInstruction"] = {"parts": [{"text": system_text}]}
            req = urllib.request.Request(
                f"{base}/v1beta/models/{model}:generateContent",
                data=json.dumps(payload).encode("utf-8"),
                method="POST",
                headers={
                    "x-goog-api-key": gem_key,
                    "Content-Type": "application/json",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    parsed = json.loads(resp.read().decode("utf-8"))
                parts = (((parsed.get("candidates") or [{}])[0].get("content") or {}).get("parts")) or []
                text = "".join(str(p.get("text", "")) for p in parts if not p.get("thought"))
                if not text.strip():
                    raise DeepSeekLlmError("Gemini returned empty candidate text")
                meta = parsed.get("usageMetadata") or {}
                gem_usage = PromptCacheUsage(
                    prompt_tokens=int(meta.get("promptTokenCount") or 0),
                    completion_tokens=int(meta.get("candidatesTokenCount") or 0),
                    cached_tokens=int(meta.get("cachedContentTokenCount") or 0),
                )
                return DeepSeekCompletionResult(
                    model=model,
                    content=text,
                    attempts=total_attempts,
                    provider="google-gemini-free",
                    usage=gem_usage,
                )
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError, DeepSeekLlmError) as exc:
                errors.append(f"google-gemini-free: {type(exc).__name__}")

        raise DeepSeekLlmError("All LLM providers failed or unconfigured: " + "; ".join(errors))
