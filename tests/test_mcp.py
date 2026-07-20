"""Tests for ggbot.tools.mcp_client."""

from __future__ import annotations

import json

import pytest

from ggbot.tools.base import ToolContext
from ggbot.tools.mcp_client import (
    MCPClient,
    MCPServerSpec,
    MCPToolProxy,
    _make_notification,
    _make_request,
    _parse_response,
    _RPCError,
)

# ---------------------------------------------------------------------------
# JSON-RPC helpers
# ---------------------------------------------------------------------------


class TestJSONRPC:
    def test_make_request(self):
        data = _make_request(1, "initialize", {"protocolVersion": "2024-11-05"})
        parsed = json.loads(data.decode("utf-8"))
        assert parsed["jsonrpc"] == "2.0"
        assert parsed["id"] == 1
        assert parsed["method"] == "initialize"
        assert parsed["params"]["protocolVersion"] == "2024-11-05"

    def test_make_notification(self):
        data = _make_notification("notifications/initialized")
        parsed = json.loads(data.decode("utf-8"))
        assert parsed["jsonrpc"] == "2.0"
        assert parsed["method"] == "notifications/initialized"
        assert "id" not in parsed

    def test_parse_response_ok(self):
        data = _parse_response(json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}))
        assert data["result"]["ok"] is True

    def test_parse_response_error(self):
        with pytest.raises(_RPCError, match="Test error"):
            _parse_response(json.dumps({"jsonrpc": "2.0", "id": 1, "error": {"code": -1, "message": "Test error"}}))

    def test_parse_response_notification(self):
        data = _parse_response(json.dumps({"jsonrpc": "2.0", "method": "progress"}))
        assert data["method"] == "progress"


# ---------------------------------------------------------------------------
# MCPToolProxy
# ---------------------------------------------------------------------------


class TestMCPToolProxy:
    def test_proxy_properties(self):
        tool_info = {
            "name": "read_file",
            "description": "Read a file",
            "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}},
        }
        proxy = MCPToolProxy(
            client=None,  # type: ignore
            proxy_name="mcp_test_read_file",
            server_name="test",
            tool_info=tool_info,
        )
        assert proxy.name == "mcp_test_read_file"
        assert proxy.description == "Read a file"
        assert proxy.parameters == tool_info["inputSchema"]


# ---------------------------------------------------------------------------
# MCPClient with mock subprocess
# ---------------------------------------------------------------------------


class MockMCPProcess:
    """Simulate an MCP server subprocess for testing."""

    def __init__(self, responses: list[str] | None = None) -> None:
        self._responses = responses or []
        self._idx = 0
        self.stdin_data: list[bytes] = []
        self.returncode: int | None = None

    @property
    def stdin(self):
        return self

    @property
    def stdout(self):
        return self

    def write(self, data: bytes) -> None:
        self.stdin_data.append(data)

    def close(self) -> None:
        pass

    async def readline(self) -> bytes:
        if self._idx >= len(self._responses):
            return b""
        resp = self._responses[self._idx]
        self._idx += 1
        return (resp + "\n").encode("utf-8")

    async def wait(self) -> int:
        return 0

    def terminate(self) -> None:
        self.returncode = -15

    def kill(self) -> None:
        self.returncode = -9


@pytest.fixture
def tool_ctx() -> ToolContext:
    from pathlib import Path
    return ToolContext(workspace=Path("/tmp"))


class TestMCPClient:
    def test_spec_defaults(self):
        spec = MCPServerSpec(name="srv", command="echo")
        assert spec.name == "srv"
        assert spec.command == "echo"
        assert spec.args == []
        assert spec.env is None
        assert spec.enabled is True

    def test_spec_disabled(self):
        spec = MCPServerSpec(name="srv", command="echo", enabled=False)
        assert spec.enabled is False

    def test_client_no_servers(self):
        client = MCPClient(servers=[])
        tools = client.get_tools()
        assert tools == []

    def test_client_with_enabled_servers(self):
        client = MCPClient(servers=[
            MCPServerSpec(name="a", command="x"),
            MCPServerSpec(name="b", command="y"),
        ])
        # Not started, so no tools yet
        tools = client.get_tools()
        assert tools == []

    def test_parse_response_notification_no_side_effect(self):
        """Notifications should not affect pending requests."""
        data = _parse_response(json.dumps({
            "jsonrpc": "2.0",
            "method": "notifications/progress",
            "params": {"progress": 50},
        }))
        assert data["method"] == "notifications/progress"

    def test_error_failure_codes(self):
        with pytest.raises(_RPCError) as exc:
            _parse_response(json.dumps({
                "jsonrpc": "2.0",
                "id": 5,
                "error": {"code": -32601, "message": "Method not found", "data": {"method": "bad"}},
            }))
        assert exc.value.code == -32601
        assert exc.value.data == {"method": "bad"}


# ---------------------------------------------------------------------------
# build_mcp_client from loader
# ---------------------------------------------------------------------------


class TestBuildMCPClient:
    def test_no_config(self):
        from ggbot.tools.loader import build_mcp_client
        client = build_mcp_client(None)  # type: ignore
        assert client is None

    def test_no_mcp_servers(self):
        from ggbot.tools.loader import build_mcp_client

        class FakeConfig:
            tools = None

        assert build_mcp_client(FakeConfig()) is None

    def test_empty_list(self):
        from ggbot.tools.loader import build_mcp_client

        class FakeTools:
            mcp_servers = []

        class FakeConfig:
            tools = FakeTools()

        assert build_mcp_client(FakeConfig()) is None

    def test_with_valid_servers(self):
        from ggbot.tools.loader import build_mcp_client

        class FakeTools:
            mcp_servers = [
                {"name": "fs", "command": "npx", "args": ["-y", "@mcp/server-filesystem"]},
            ]

        class FakeConfig:
            tools = FakeTools()

        client = build_mcp_client(FakeConfig())
        assert client is not None

    def test_skip_invalid_entries(self):
        from ggbot.tools.loader import build_mcp_client

        class FakeTools:
            mcp_servers = [
                {"name": "", "command": "x"},   # missing name
                {"command": "x"},               # no name at all
                {"name": "ok", "command": "x"}, # valid
            ]

        class FakeConfig:
            tools = FakeTools()

        client = build_mcp_client(FakeConfig())
        assert client is not None
        # Only the valid one should be included
        assert len(client._specs) == 1
