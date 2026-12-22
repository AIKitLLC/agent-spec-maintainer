# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Unit tests for the inbound stdio MCP server exposing the 6 canonical osm.* tools."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agentspec_maintainer.osm_mcp_server import OSM_TOOLS, OsmMcpServer

REPO_ROOT = Path(__file__).resolve().parents[1]


class OsmMcpServerTest(unittest.TestCase):
    def test_lists_all_six_canonical_tools_and_dispatches(self) -> None:
        server = OsmMcpServer(repo_root=REPO_ROOT)
        init_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init_resp is not None
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "agent-spec-maintainer-mcp")

        self.assertIsNone(
            server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
        )

        list_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        assert list_resp is not None
        names = [t["name"] for t in list_resp["result"]["tools"]]
        self.assertEqual(
            names,
            [
                "osm.list_pairs",
                "osm.detect_drift",
                "osm.run_dogfood_selfcheck",
                "osm.self_rebuild_rerun",
                "osm.cross_compare",
                "osm.query_lessons",
            ],
        )
        self.assertEqual(len(OSM_TOOLS), 6)

        pairs_resp = server.handle_request(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "osm.list_pairs", "arguments": {}}}
        )
        assert pairs_resp is not None
        self.assertFalse(pairs_resp["result"]["isError"])
        pair = pairs_resp["result"]["structuredContent"]["pairs"][0]
        self.assertEqual(pair["id"], "agent-spec")
        self.assertEqual(pair["upstream_repo"], "oracle/agent-spec")
        self.assertEqual(pair["fork_repo"], "AIKitLLC/agent-spec")
        self.assertFalse(pair["upstream_automation"])

        selfcheck_resp = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "osm.run_dogfood_selfcheck", "arguments": {}},
            }
        )
        assert selfcheck_resp is not None
        self.assertTrue(selfcheck_resp["result"]["structuredContent"]["all_passed"])

        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "runtime-manifest.json"
            rebuild_resp = server.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "osm.self_rebuild_rerun",
                        "arguments": {"manifest_path": str(manifest)},
                    },
                }
            )
            assert rebuild_resp is not None
            body = json.loads(rebuild_resp["result"]["content"][0]["text"])
            self.assertEqual(body["generation_before"], 0)
            self.assertEqual(body["generation_after"], 1)
            self.assertTrue(body["rerun_passed"])

        unknown_resp = server.handle_request(
            {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "osm.nope", "arguments": {}}}
        )
        assert unknown_resp is not None
        self.assertTrue(unknown_resp["result"]["isError"])


if __name__ == "__main__":
    unittest.main()
