"""MCP (Model Context Protocol) client for ggbot.

Connects to external MCP servers via stdio subprocess transport (JSON-RPC
2.0), discovers their tools, and exposes them as native :class:`Tool`
instances through :class:`MCPToolProxy`.

Usage::

    client = MCPClient(servers=[MCPServerSpec(name="filesystem", command="npx",
        args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"])])
    await client.start()
    tools = client.get_tools()
    # Register `tools` in ToolRegistry
    result = await client.call_tool("mcp_filesystem_read_file", {"path": "/tmp/x"})
    await client.stop()
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any

from ggbot.bus.events import ToolResult
from ggbot.tools.base import Tool, ToolContext

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# JSON-RPC 2.0 helpers
# ---------------------------------------------------------------------------

_JSONRPC_VERSION = "2.0"
_REQUEST_TIMEOUT = 30.0  # seconds


@dataclass
class _RPCError(Exception):
    code: int
    message: str
    data: Any = None


def _make_request(msg_id: int, method: str, params: dict[str, Any] | None = None) -> bytes:
    """Encode a JSON-RPC request."""
    payload: dict[str, Any] = {"jsonrpc": _JSONRPC_VERSION, "id": msg_id, "method": method}
    if params is not None:
        payload["params"] = params
    return (json.dumps(payload) + "\n").encode("utf-8")


def _make_notification(method: str, params: dict[str, Any] | None = None) -> bytes:
    """Encode a JSON-RPC notification (no id, no response expected)."""
    payload: dict[str, Any] = {"jsonrpc": _JSONRPC_VERSION, "method": method}
    if params is not None:
        payload["params"] = params
    return (json.dumps(payload) + "\n").encode("utf-8")


def _parse_response(line: str) -> dict[str, Any]:
    """Parse a single JSON-RPC response line.  Raises _RPCError on error."""
    try:
        data = json.loads(line)
    except json.JSONDecodeError as e:
        raise _RPCError(-32700, f"Parse error: {e}") from e
    if "error" in data:
        err = data["error"]
        raise _RPCError(err.get("code", -1), err.get("message", "Unknown"), err.get("data"))
    if "result" not in data and "method" not in data:
        raise _RPCError(-32603, f"Invalid response: {line[:200]}")
    return data


# ---------------------------------------------------------------------------
# MCPServerSpec
# ---------------------------------------------------------------------------


@dataclass
class MCPServerSpec:
    """Configuration for one MCP server."""

    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] | None = None
    cwd: str | None = None
    enabled: bool = True


# ---------------------------------------------------------------------------
# MCPClient
# ---------------------------------------------------------------------------


class _MCPServerConnection:
    """Manages a single MCP server subprocess and JSON-RPC communication."""

    def __init__(self, spec: MCPServerSpec) -> None:
        self.spec = spec
        self._proc: asyncio.subprocess.Process | None = None
        self._next_id = 1
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._reader_task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()
        self._tools: list[dict[str, Any]] = []

    # ---- lifecycle ----

    async def start(self) -> None:
        """Launch the subprocess and perform MCP handshake."""
        env = None
        if self.spec.env:
            import os  # noqa: F811
            env = dict(os.environ)
            env.update(self.spec.env)

        logger.info("Starting MCP server %s: %s %s (cwd=%s)", self.spec.name, self.spec.command, " ".join(self.spec.args), self.spec.cwd or ".")
        self._proc = await asyncio.create_subprocess_exec(
            self.spec.command,
            *self.spec.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            cwd=self.spec.cwd,
        )
        self._reader_task = asyncio.create_task(self._read_loop())

        # 1. initialize
        init_result = await self._call("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "clientInfo": {"name": "ggbot", "version": "0.1.0"},
        })
        logger.debug("MCP %s initialized: %s", self.spec.name, init_result.get("serverInfo", {}))

        # 2. send initialized notification
        self._send_notification("notifications/initialized")

        # 3. list tools
        tools_result = await self._call("tools/list", {})
        self._tools = tools_result.get("tools", [])
        logger.info("MCP %s discovered %d tools", self.spec.name, len(self._tools))

    async def stop(self) -> None:
        """Terminate the subprocess."""
        if self._reader_task is not None:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except asyncio.CancelledError:
                pass
            self._reader_task = None

        if self._proc is not None:
            try:
                self._proc.stdin.close()
            except Exception:
                pass
            try:
                self._proc.terminate()
                await asyncio.wait_for(self._proc.wait(), timeout=5.0)
            except TimeoutError:
                self._proc.kill()
                await self._proc.wait()
            except Exception:
                pass
            self._proc = None

        # Reject all pending futures
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(_RPCError(-32000, "Server disconnected"))
        self._pending.clear()

    # ---- tool info ----

    @property
    def tools(self) -> list[dict[str, Any]]:
        return list(self._tools)

    # ---- JSON-RPC ----

    async def _call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Send a request and wait for the response."""
        async with self._lock:
            msg_id = self._next_id
            self._next_id += 1
            fut: asyncio.Future[dict[str, Any]] = asyncio.get_event_loop().create_future()
            self._pending[msg_id] = fut
            try:
                self._send_raw(_make_request(msg_id, method, params))
                return await asyncio.wait_for(fut, timeout=_REQUEST_TIMEOUT)
            finally:
                self._pending.pop(msg_id, None)

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        """Execute a tool on this server and return a ToolResult."""
        try:
            result = await self._call("tools/call", {"name": tool_name, "arguments": arguments})
            content = result.get("content", [])
            text_parts: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "text":
                        text_parts.append(str(item.get("text", "")))
                    elif item.get("type") == "image":
                        text_parts.append(f"[image: {item.get('mimeType', 'unknown')}]")
                    elif item.get("type") == "resource":
                        text_parts.append(f"[resource: {item.get('resource', {})}]")
                    else:
                        text_parts.append(json.dumps(item))
                else:
                    text_parts.append(str(item))
            is_error = result.get("isError", False)
            output = "\n".join(text_parts)
            return ToolResult(
                tool_call_id="",
                name=tool_name,
                output=output,
                is_error=is_error,
            )
        except _RPCError as e:
            return ToolResult(
                tool_call_id="",
                name=tool_name,
                output=f"MCP error [{e.code}]: {e.message}",
                is_error=True,
            )

    def _send_raw(self, data: bytes) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise _RPCError(-32000, "Server not connected")
        self._proc.stdin.write(data)

    def _send_notification(self, method: str, params: dict[str, Any] | None = None) -> None:
        self._send_raw(_make_notification(method, params))

    async def _read_loop(self) -> None:
        """Continuously read JSON-RPC responses from stdout."""
        if self._proc is None or self._proc.stdout is None:
            return
        try:
            while True:
                line_bytes = await self._proc.stdout.readline()
                if not line_bytes:
                    break
                line = line_bytes.decode("utf-8").strip()
                if not line:
                    continue
                try:
                    data = _parse_response(line)
                except _RPCError as e:
                    logger.warning("MCP %s parse error: %s", self.spec.name, e)
                    continue

                # Match response to pending request
                msg_id = data.get("id")
                if msg_id is not None and msg_id in self._pending:
                    fut = self._pending[msg_id]
                    if not fut.done():
                        if "error" in data:
                            err = data["error"]
                            fut.set_exception(_RPCError(err.get("code", -1), err.get("message", "Unknown"), err.get("data")))
                        else:
                            fut.set_result(data.get("result", {}))
                # Notifications (no id) — may include progress, resource updates, etc.
                # We log them for now.
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("MCP %s reader error", self.spec.name)


class MCPClient:
    """Manages multiple MCP server connections and tool proxying."""

    def __init__(self, servers: list[MCPServerSpec] | None = None) -> None:
        self._specs: list[MCPServerSpec] = servers or []
        self._connections: dict[str, _MCPServerConnection] = {}
        self._tool_map: dict[str, tuple[str, str]] = {}  # proxy_name → (server_name, tool_name)

    # ---- lifecycle ----

    async def start(self) -> None:
        """Connect to all enabled MCP servers and discover tools."""
        for spec in self._specs:
            if not spec.enabled:
                continue
            try:
                conn = _MCPServerConnection(spec)
                await conn.start()
                self._connections[spec.name] = conn
                # Build tool name mapping
                for tool_info in conn.tools:
                    tool_name = tool_info.get("name", "")
                    if not tool_name:
                        continue
                    proxy_name = f"mcp_{spec.name}_{tool_name}"
                    self._tool_map[proxy_name] = (spec.name, tool_name)
            except Exception:
                logger.exception("Failed to start MCP server %s", spec.name)

    async def stop(self) -> None:
        """Stop all MCP server connections."""
        for conn in self._connections.values():
            await conn.stop()
        self._connections.clear()
        self._tool_map.clear()

    # ---- tool proxy factory ----

    def get_tools(self) -> list[Tool]:
        """Return :class:`MCPToolProxy` instances for all discovered tools."""
        proxies: list[Tool] = []
        for server_name, conn in self._connections.items():
            for tool_info in conn.tools:
                tool_name = tool_info.get("name", "")
                if not tool_name:
                    continue
                proxy_name = f"mcp_{server_name}_{tool_name}"
                proxies.append(MCPToolProxy(
                    client=self,
                    proxy_name=proxy_name,
                    server_name=server_name,
                    tool_info=tool_info,
                ))
        return proxies

    # ---- tool execution ----

    async def call_tool(self, proxy_name: str, arguments: dict[str, Any]) -> ToolResult:
        """Execute a proxied MCP tool by its proxy name."""
        mapping = self._tool_map.get(proxy_name)
        if mapping is None:
            return ToolResult(
                tool_call_id="",
                name=proxy_name,
                output=f"Unknown MCP tool: {proxy_name}",
                is_error=True,
            )
        server_name, tool_name = mapping
        conn = self._connections.get(server_name)
        if conn is None:
            return ToolResult(
                tool_call_id="",
                name=proxy_name,
                output=f"MCP server '{server_name}' not connected",
                is_error=True,
            )
        return await conn.call_tool(tool_name, arguments)


# ---------------------------------------------------------------------------
# MCPToolProxy
# ---------------------------------------------------------------------------


class MCPToolProxy(Tool):
    """A :class:`Tool` that delegates execution to an MCP server.

    Each proxy wraps a single tool discovered from an MCP server.
    The proxy name follows the pattern ``mcp_{server}_{tool}`` to avoid
    collisions and to make the source server identifiable.
    """

    external_schema = True

    def __init__(
        self,
        client: MCPClient,
        proxy_name: str,
        server_name: str,
        tool_info: dict[str, Any],
    ) -> None:
        self._client = client
        self._proxy_name = proxy_name
        self._server_name = server_name
        self._tool_name = tool_info.get("name", proxy_name)
        self._desc = tool_info.get("description", f"MCP tool {self._tool_name}")
        self._params: dict[str, Any] = tool_info.get("inputSchema", {"type": "object", "properties": {}})

    @property
    def name(self) -> str:
        return self._proxy_name

    @property
    def description(self) -> str:
        return self._desc

    @property
    def parameters(self) -> dict[str, Any]:
        return self._params

    @property
    def read_only(self) -> bool:
        # MCP tools don't declare this; assume write-capable
        return False

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """Execute the proxied MCP tool.

        The signature matches :meth:`Tool.execute` so that
        :class:`ToolRegistry` can call it uniformly.
        """
        result = await self._client.call_tool(self._proxy_name, arguments)
        return ToolResult(
            tool_call_id=result.tool_call_id,
            name=result.name,
            output=result.output,
            is_error=result.is_error,
        )
