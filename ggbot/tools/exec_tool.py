"""Shell / command execution tool with safety guardrails."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

from ggbot.bus.events import ToolResult
from ggbot.config import ToolConfig
from ggbot.tools.base import Tool, ToolContext

logger = logging.getLogger(__name__)

# Patterns that indicate destructive / dangerous commands
_DANGEROUS_PATTERNS = [
    re.compile(r"rm\s+-rf\s+[/~]"),
    re.compile(r"mkfs"),
    re.compile(r"dd\s+if=/dev/zero"),
    re.compile(r":\(\)\{\s*:\|:\&\s*\};:"),  # fork bomb
    re.compile(r">\s*/dev/sd[a-z]"),
    re.compile(r"curl\s+.*\|\s*(sh|bash)"),  # pipe curl to shell
    re.compile(r"wget\s+.*\|\s*(sh|bash)"),  # pipe wget to shell
]


def _contains_token(command: str, token: str) -> bool:
    """Check if *token* appears as a whole word in *command*.

    Splits command on whitespace and common shell metacharacters
    so that ``r m`` does not match ``rm``.
    """
    # Split on whitespace and common shell separators
    parts = re.split(r"[\s;|&<>()`$]+", command)
    return token in parts


class ExecTool(Tool):
    """Execute a shell command inside the workspace directory."""

    def __init__(self, config: ToolConfig | None = None) -> None:
        self.config = config or ToolConfig()

    @property
    def name(self) -> str:
        return "exec"

    @property
    def description(self) -> str:
        return (
            "Execute a shell command. "
            "Runs inside the workspace directory. "
            "Prefer simple, read-only commands. "
            "Do NOT use interactive commands."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to execute",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in seconds (default 30, max 120)",
                    "default": 30,
                },
            },
            "required": ["command"],
        }

    @property
    def exclusive(self) -> bool:
        """Commands run serially to avoid side-effect races."""
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        command: str = arguments.get("command", "")
        timeout = min(int(arguments.get("timeout", 30)), 120)
        if not command.strip():
            return _error("Empty command.")

        # 1. Blocklist check (token-based to prevent spacing bypasses)
        for pattern in self.config.shell_blocklist:
            if _contains_token(command, pattern):
                return _error(
                    f"Command blocked by safety policy: contains '{pattern}'"
                )

        # 2. Dangerous pattern check
        for pattern in _DANGEROUS_PATTERNS:
            if pattern.search(command):
                return _error(
                    f"Command matches dangerous pattern: {pattern.pattern}"
                )

        # 3. Execute with timeout
        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(ctx.workspace),
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(), timeout=timeout
                )
            except TimeoutError:
                proc.kill()
                await proc.wait()
                return _error(f"Command timed out after {timeout} seconds.")

            out = stdout.decode("utf-8", errors="replace").strip()
            err = stderr.decode("utf-8", errors="replace").strip()

            if proc.returncode != 0:
                output = f"Exit code {proc.returncode}\n"
                if err:
                    output += f"stderr:\n{err}\n"
                if out:
                    output += f"stdout:\n{out}"
                return ToolResult(
                    tool_call_id="",
                    name=self.name,
                    output=output.strip(),
                    is_error=True,
                )

            output = out
            if err:
                output += f"\nstderr:\n{err}"
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=output.strip(),
                is_error=False,
            )
        except Exception as exc:
            logger.exception("Shell command failed: %s", command)
            return _error(str(exc))


def _error(msg: str) -> ToolResult:
    return ToolResult(tool_call_id="", name="", output=msg, is_error=True)
