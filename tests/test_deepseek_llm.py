# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Unit tests for DeepSeek Flash LLM client, OpenRouter/Gemini fallback, and wire payload contract."""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from rul_codegraph_mcp.deepseek_llm import (
    DEFAULT_DEEPSEEK_MAX_OUTPUT_TOKENS,
    DeepSeekFlashLlmClient,
    DeepSeekLlmError,
    FallbackLlmClient,
    resolve_deepseek_llm_config,
)


class DeepSeekLlmTest(unittest.TestCase):
    def test_defaults_and_loopback_validation(self) -> None:
        cfg = resolve_deepseek_llm_config({})
        self.assertEqual(cfg.provider, "deepseek")
        self.assertEqual(cfg.base_url, "https://api.deepseek.com/v1")
        self.assertEqual(cfg.default_model, "deepseek-flash")
        self.assertEqual(cfg.model_chain, ("deepseek-flash",))
        self.assertEqual(cfg.api_key_envs, ("DEEPSEEK_API_KEY",))
        self.assertEqual(cfg.models_env, "OSM_DEEPSEEK_MODELS")
        self.assertEqual(cfg.max_output_tokens, DEFAULT_DEEPSEEK_MAX_OUTPUT_TOKENS)
        self.assertTrue(cfg.omit_json_object_response_format)
        self.assertFalse(cfg.api_key_configured)

        # DEEPSEEK_BASE_URL and DEEPSEEK_MODEL overrides work cleanly
        over = resolve_deepseek_llm_config(
            {
                "DEEPSEEK_BASE_URL": "http://127.0.0.1:9000/v1/",
                "DEEPSEEK_MODEL": "deepseek-flash-preview",
            }
        )
        self.assertEqual(over.base_url, "http://127.0.0.1:9000/v1")
        self.assertEqual(over.default_model, "deepseek-flash-preview")
        self.assertEqual(over.model_chain, ("deepseek-flash-preview",))

        with self.assertRaises(DeepSeekLlmError):
            resolve_deepseek_llm_config({"OSM_DEEPSEEK_BASE_URL": "http://remote.example.invalid/v1"})
        with self.assertRaises(DeepSeekLlmError):
            resolve_deepseek_llm_config({"DEEPSEEK_BASE_URL": "http://remote.example.invalid/v1"})

    def test_deepseek_503_fallback_and_wire_payload_contract(self) -> None:
        seen_bodies: list[dict] = []
        seen_auths: list[str] = []
        fixture_value = "-".join(["deepseek", "alias", "fixture"])

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_bodies.append(body)
                seen_auths.append(self.headers.get("Authorization", ""))
                if self.path.endswith("/chat/completions") and body.get("model") == "deepseek-flash":
                    self.send_response(503)
                    self.end_headers()
                    self.wfile.write(b'{"error":"busy"}')
                    return
                if self.path.endswith("/chat/completions"):
                    payload = json.dumps(
                        {
                            "choices": [{"message": {"content": '{"ok":true}'}}],
                            "usage": {
                                "prompt_tokens": 1000,
                                "completion_tokens": 25,
                                "prompt_cache_hit_tokens": 960,
                                "prompt_cache_miss_tokens": 40,
                                "prompt_tokens_details": {"cached_tokens": 960},
                            },
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(404)
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = DeepSeekFlashLlmClient(
                env={
                    "DEEPSEEK_API_KEY": fixture_value,
                    "OSM_DEEPSEEK_BASE_URL": f"http://127.0.0.1:{port}/v1",
                    "OSM_DEEPSEEK_MODELS": "deepseek-flash,deepseek-chat",
                }
            )
            result = client.chat_completion([{"role": "user", "content": "ping"}])
            self.assertEqual(result.provider, "deepseek")
            self.assertEqual(result.model, "deepseek-chat")
            self.assertEqual(result.attempts, 2)
            self.assertEqual(result.usage.prompt_cache_hit_tokens, 960)
            self.assertEqual(result.usage.prompt_cache_miss_tokens, 40)
            self.assertEqual(result.usage.cached_tokens, 960)
            self.assertEqual(result.usage.hit_rate_pct, 96.0)
            self.assertEqual(len(seen_bodies), 2)
            self.assertEqual(seen_auths, [f"Bearer {fixture_value}", f"Bearer {fixture_value}"])
            for body in seen_bodies:
                self.assertEqual(body["max_tokens"], 262_144)
                self.assertEqual(body["user_id"], "osm-agent-spec")
                self.assertNotIn("response_format", body)

            # FallbackLlmClient falls over to OpenRouter :free when DeepSeek fails
            or_fixture = "-".join(["openrouter", "fixture"])
            fallback = FallbackLlmClient(
                env={
                    "DEEPSEEK_API_KEY": fixture_value,
                    "OSM_DEEPSEEK_BASE_URL": f"http://127.0.0.1:{port}/v1",
                    "OSM_DEEPSEEK_MODELS": "deepseek-flash",
                    "OPENROUTER_API_KEY": or_fixture,
                    "OSM_OPENROUTER_BASE_URL": f"http://127.0.0.1:{port}/or/v1",
                }
            )
            self.assertEqual(fallback.configured_providers(), ["deepseek", "openrouter-free"])
            fb_res = fallback.chat_completion([{"role": "user", "content": "ping"}])
            self.assertEqual(fb_res.provider, "openrouter-free")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
