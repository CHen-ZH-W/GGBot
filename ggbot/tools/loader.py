"""ToolLoader — discovers built-in and plugin tools.

Built-in tools are imported directly from this package.
Plugin tools are discovered via ``importlib.metadata.entry_points``
under the group ``"ggbot.tools"``.
"""

from __future__ import annotations

import logging
from importlib.metadata import entry_points
from typing import Any

from ggbot.tools.base import Tool
from ggbot.tools.exec_tool import ExecTool
from ggbot.tools.file_tool import (
    ApplyPatchTool,
    EditFileTool,
    FindFilesTool,
    GrepTool,
    ListDirTool,
    ReadFileTool,
    WriteFileTool,
)
from ggbot.tools.mcp_client import MCPClient, MCPServerSpec
from ggbot.tools.web_tool import WebFetchTool, WebSearchTool

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Built-in tool registry
# ---------------------------------------------------------------------------

_BUILTIN_TOOLS: list[type[Tool]] = [
    ReadFileTool,
    WriteFileTool,
    EditFileTool,
    ApplyPatchTool,
    ListDirTool,
    FindFilesTool,
    GrepTool,
    ExecTool,
    WebSearchTool,
    WebFetchTool,
]


def load_builtin_tools() -> list[Tool]:
    """Instantiate all built-in tools."""
    instances: list[Tool] = []
    for cls in _BUILTIN_TOOLS:
        try:
            instances.append(cls())
        except Exception:
            logger.exception("Failed to instantiate built-in tool %s", cls.__name__)
    return instances


def load_plugin_tools() -> list[Tool]:
    """Discover and instantiate tools from ``ggbot.tools`` entry points.

    Each entry point should be a callable that returns either a single
    ``Tool`` instance or a list / tuple of ``Tool`` instances.
    """
    instances: list[Tool] = []
    try:
        eps = entry_points(group="ggbot.tools")
    except Exception:
        # importlib.metadata.entry_points API changed across Python
        # versions; fall back to the older style.
        try:
            all_eps = entry_points()
            eps = all_eps.get("ggbot.tools", [])  # type: ignore[attr-defined]
        except Exception:
            logger.warning("Could not scan entry_points for ggbot.tools")
            return instances

    for ep in eps:
        try:
            factory = ep.load()
            result = factory()
            if isinstance(result, Tool):
                instances.append(result)
            elif isinstance(result, (list, tuple)):
                for item in result:
                    if isinstance(item, Tool):
                        instances.append(item)
                    else:
                        logger.warning(
                            "Entry point %s returned non-Tool item: %r", ep.name, item
                        )
            else:
                logger.warning(
                    "Entry point %s returned unexpected type: %r", ep.name, result
                )
        except Exception:
            logger.exception("Failed to load tool plugin %s", ep.name)

    return instances


def load_all_tools() -> list[Tool]:
    """Load built-in tools followed by plugin tools."""
    builtins = load_builtin_tools()
    plugins = load_plugin_tools()
    # Plugins can override builtins by name if desired — here we keep both
    # and let the caller (ToolRegistry) decide deduplication policy.
    return builtins + plugins


def build_mcp_client(config: Any) -> MCPClient | None:
    """Build an MCPClient from GGBotConfig.tools.mcp_servers.

    Returns None if no servers are configured or enabled.
    The caller is responsible for calling ``await client.start()``
    and ``client.get_tools()`` at the right time.
    """
    try:
        tool_config = getattr(config, "tools", None)
        if tool_config is None:
            return None
        raw_servers = getattr(tool_config, "mcp_servers", [])
        if not raw_servers:
            return None
    except Exception:
        return None

    specs: list[MCPServerSpec] = []
    for entry in raw_servers:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name", "")
        command = entry.get("command", "")
        if not name or not command:
            logger.warning("Skipping MCP server entry with missing name/command: %r", entry)
            continue
        args = entry.get("args", [])
        if not isinstance(args, list):
            args = []
        env = entry.get("env")
        enabled = entry.get("enabled", True)
        cwd = entry.get("cwd")
        specs.append(MCPServerSpec(name=str(name), command=str(command), args=args, env=env, cwd=cwd, enabled=bool(enabled)))

    if not specs:
        return None
    return MCPClient(servers=specs)
