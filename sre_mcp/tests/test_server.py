"""The MCP server lists the catalog and runs tools on the simulator."""
import asyncio
import json
import unittest

from simulation import tools as T
from sre_mcp.server import SimBackend, build_server


def _json(result):
    if hasattr(result, "structured_content") and result.structured_content:
        sc = result.structured_content
        return sc.get("result", sc)
    return json.loads(result.content[0].text)


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.backend = SimBackend("online_boutique", "test", 3)
        self.server = build_server(self.backend)

    def test_lists_every_tool_with_service_enum(self):
        tools = asyncio.run(self.server.list_tools())
        self.assertEqual({t.name for t in tools}, set(T.ALL_TOOLS))
        restart = next(t for t in tools if t.name == "restart")
        schema = json.dumps(restart.input_schema if hasattr(restart, "input_schema") else restart.inputSchema)
        self.assertIn("cartservice", schema)
        self.assertFalse(restart.annotations.read_only_hint)

    def test_calls_reach_the_simulator(self):
        res = _json(asyncio.run(self.server.call_tool("get_service_health", {"service": "frontend"})))
        self.assertEqual(res["service"], "frontend")
        self.assertEqual(self.backend.env.t, 1)
        res = _json(asyncio.run(self.server.call_tool("list_alerts", {})))
        self.assertIn("alerts", res)

    def test_bad_service_is_rejected_by_the_schema(self):
        from mcp.server.mcpserver.exceptions import ToolError
        with self.assertRaises(ToolError):
            asyncio.run(self.server.call_tool("restart", {"service": "not-a-service"}))
        self.assertEqual(self.backend.env.stats["writes"], 0)


if __name__ == "__main__":
    unittest.main()
