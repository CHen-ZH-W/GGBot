"""Load configured built-in tools and construct the MCP client."""

from __future__ import annotations

import logging
from typing import Any

from ggbot.config import ResearchConfig, ToolConfig
from ggbot.tools.base import Tool
from ggbot.tools.exec_tool import ExecTool
from ggbot.tools.file_tool import ApplyPatchTool, GrepTool, ListFilesTool, ReadFileTool
from ggbot.tools.mcp_client import MCPClient, MCPServerSpec
from ggbot.tools.web_tool import WebDownloadTool, WebFetchTool, WebSearchTool

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Built-in tool registry
# ---------------------------------------------------------------------------

_BUILTIN_TOOLS: list[type[Tool]] = [
    ReadFileTool,
    ApplyPatchTool,
    ListFilesTool,
    GrepTool,
    ExecTool,
    WebSearchTool,
    WebFetchTool,
    WebDownloadTool,
]


def load_builtin_tools(
    config: ToolConfig | None = None, *, research: ResearchConfig | None = None,
) -> list[Tool]:
    """Instantiate only enabled tools. Named grants never expand to an entire group."""
    config = config or ToolConfig()
    instances: list[Tool] = []
    enabled = set(config.enabled)
    retired = enabled & {"write_file", "edit_file", "list_dir", "find_files"}
    if retired:
        logger.warning("Retired tools ignored: %s. Review apply_patch and list_files grants.", sorted(retired))
    for cls in _BUILTIN_TOOLS:
        try:
            if cls is ExecTool:
                tool = ExecTool(config)
            elif cls is WebDownloadTool:
                tool = WebDownloadTool(research)
            else:
                tool = cls()
            group = (
                "shell" if cls is ExecTool else
                "web" if cls in (WebSearchTool, WebFetchTool, WebDownloadTool) else "file"
            )
            if group in enabled or tool.name in enabled:
                instances.append(tool)
        except Exception:
            logger.exception("Failed to instantiate built-in tool %s", cls.__name__)
    # Keep read-only browsing when the shell is unavailable or restricted.
    # An explicit list_files grant always takes precedence over this default.
    if ("list_files" not in enabled and not config.shell_allowlist
            and any(tool.name == "exec" for tool in instances)):
        instances = [tool for tool in instances if tool.name != "list_files"]
    return instances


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
