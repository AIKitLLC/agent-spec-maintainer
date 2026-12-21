# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Unit tests for Meta Muse LLM client, OpenRouter/Gemini fallback, and wire payload contract."""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from rul_codegraph_mcp.meta_llm import (
    DEFAULT_META_MAX_OUTPUT_TOKENS,
    FallbackLlmClient,
    MetaLlmError,
    MetaMuseLlmClient,
    resolve_meta_llm_config,
)


class MetaLlmTest(unittest.TestCase):
    def test_defaults_and_loopback_validation(self) -> None:
        cfg = resolve_meta_llm_config({})
        self.assertEqual(cfg.provider, "meta-model-api")
        self.assertEqual(cfg.base_url, "https://api.meta.ai/v1")
        self.assertEqual(cfg.default_model, "muse-ember-1.1")
        self.assertEqual(cfg.model_chain, ("muse-ember-1.1", "muse-ember-1.0"))
        self.assertEqual(cfg.max_output_tokens, DEFAULT_META_MAX_OUTPUT_TOKENS)
        self.assertTrue(cfg.omit_json_object_response_format)
        self.assertFalse(cfg.api_key_configured)

        with self.assertRaises(MetaLlmError):
            resolve_meta_llm_config({"OSM_META_BASE_URL": "http://remote.example.invalid/v1"})

    def test_meta_503_fallback_alias_and_wire_payload_contract(self) -> None:
        seen_bodies: list[dict] = []
        seen_auths: list[str] = []
        fixture_value = "-".join(["meta", "alias", "fixture"])

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_bodies.append(body)
                seen_auths.append(self.headers.get("Authorization", ""))
                if self.path.endswith("/chat/completions") and body.get("model") == "muse-ember-1.1":
                    self.send_response(503)
                    self.end_headers()
                    self.wfile.write(b'{"error":"busy"}')
                    return
                if self.path.endswith("/chat/completions"):
                    payload = json.dumps({"choices": [{"message": {"content": '{"ok":true}'}}]}).encode("utf-8")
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
            client = MetaMuseLlmClient(
                env={
                    "MODEL_API_KEY": fixture_value,
                    "OSM_META_BASE_URL": f"http://127.0.0.1:{port}/v1",
                    "OSM_META_MODELS": "muse-ember-1.1,muse-ember-1.0",
                }
            )
            result = client.chat_completion([{"role": "user", "content": "ping"}])
            self.assertEqual(result.model, "muse-ember-1.0")
            self.assertEqual(result.attempts, 2)
            self.assertEqual(len(seen_bodies), 2)
            self.assertEqual(seen_auths, [f"Bearer {fixture_value}", f"Bearer {fixture_value}"])
            for body in seen_bodies:
                self.assertEqual(body["max_tokens"], 262_144)
                self.assertNotIn("response_format", body)

            # FallbackLlmClient falls over to OpenRouter :free when Meta fails
            or_fixture = "-".join(["openrouter", "fixture"])
            fallback = FallbackLlmClient(
                env={
                    "META_API_KEY": fixture_value,
                    "OSM_META_BASE_URL": f"http://127.0.0.1:{port}/v1",
                    "OSM_META_MODELS": "muse-ember-1.1",
                    "OPENROUTER_API_KEY": or_fixture,
                    "OSM_OPENROUTER_BASE_URL": f"http://127.0.0.1:{port}/or/v1",
                }
            )
            self.assertEqual(fallback.configured_providers(), ["meta-model-api", "openrouter-free"])
            fb_res = fallback.chat_completion([{"role": "user", "content": "ping"}])
            self.assertEqual(fb_res.provider, "openrouter-free")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
