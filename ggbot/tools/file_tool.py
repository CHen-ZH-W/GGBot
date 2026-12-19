"""File-system tools — read, write, list, search and patch files inside the workspace."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ggbot.bus.events import ToolResult
from ggbot.tools.base import Tool, ToolContext
from ggbot.tools.patch import apply_changes

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve(workspace: Path, rel: str) -> Path | None:
    """Resolve a relative path inside the workspace.

    Returns *None* if the resolved path escapes the workspace.
    """
    target = (workspace / rel).resolve()
    workspace_resolved = workspace.resolve()
    try:
        target.relative_to(workspace_resolved)
    except ValueError:
        return None
    return target


def _error(msg: str) -> ToolResult:
    return ToolResult(tool_call_id="", name="", output=msg, is_error=True)


# ---------------------------------------------------------------------------
# ReadFileTool
# ---------------------------------------------------------------------------


class ReadFileTool(Tool):
    """Read the contents of a file."""

    name = "read_file"
    read_only = True
    description = "Read workspace text by line, starting at zero-based offset."
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "offset": {"type": "integer", "minimum": 0, "default": 0},
            "limit": {"type": "integer", "minimum": 1, "default": 200},
        },
        "required": ["path"],
        "additionalProperties": False,
    }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        rel = arguments.get("path", "")
        offset = int(arguments.get("offset", 0))
        limit = int(arguments.get("limit", 200))
        target = _resolve(ctx.workspace, rel)
        if target is None:
            return _error("Path escapes workspace.")
        try:
            lines = target.read_text(encoding="utf-8").splitlines()
            if offset >= max(1, len(lines)):
                return _error(f"Offset {offset} exceeds file length ({len(lines)} lines)")
            selected = lines[offset : offset + limit]
            result = "\n".join(selected)
            if offset + limit < len(lines):
                result += f"\n\n... ({len(lines) - offset - limit} more lines)"
            return ToolResult(
                tool_call_id="", name=self.name, output=result, is_error=False
            )
        except FileNotFoundError:
            return _error(f"File not found: {rel}")
        except IsADirectoryError:
            return _error(f"Path is a directory: {rel}")
        except Exception as exc:
            return _error(str(exc))


# ---------------------------------------------------------------------------
# ApplyPatchTool
# ---------------------------------------------------------------------------


class ApplyPatchTool(Tool):
    """One guarded mutation entry for workspace text files."""

    name = "apply_patch"
    description = (
        "Create UTF-8 files with path + content, or replace unique old_text with new_text at path. "
        "Use patch for unified diffs. Omit path for multi-file --- a/path +++ b/path diffs. "
        "Use /dev/null to create/delete."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "minLength": 1},
            "content": {"type": "string"},
            "old_text": {"type": "string", "minLength": 1},
            "new_text": {"type": "string"},
            "patch": {"type": "string", "minLength": 1},
        },
        "oneOf": [
            {"required": ["path", "content"], "maxProperties": 2},
            {"required": ["path", "old_text", "new_text"], "maxProperties": 3},
            {"required": ["patch"], "propertyNames": {"enum": ["path", "patch"]}},
        ],
        "additionalProperties": False,
    }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            changed = apply_changes(ctx.workspace, arguments)
        except (OSError, ValueError, RuntimeError) as exc:
            return _error(str(exc))
        return ToolResult("", self.name, "Patched: " + ", ".join(changed))


class ListFilesTool(Tool):
    """Directory browsing and glob search for workspaces without general shell access."""

    name = "list_files"
    read_only = True
    description = "List directory entries, or recursively find paths matching a glob such as *.py."
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "default": "."},
            "pattern": {"type": "string", "minLength": 1},
        },
        "additionalProperties": False,
    }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        root = ctx.workspace.resolve()
        target = _resolve(root, arguments.get("path", "."))
        if target is None:
            return _error("Path escapes workspace.")
        pattern = arguments.get("pattern")
        if pattern and (Path(pattern).anchor or ".." in Path(pattern).parts):
            return _error("Expected a relative glob within the workspace.")
        try:
            if not target.is_dir():
                return _error(f"Directory not found: {arguments.get('path', '.')}")
            entries = target.rglob(pattern) if pattern else target.iterdir()
            lines = []
            for entry in entries:
                if not entry.resolve().is_relative_to(root):
                    continue
                if pattern:
                    lines.append(str(entry.relative_to(root)))
                else:
                    prefix = "[D]" if entry.is_dir() else "[F]"
                    size = f" {entry.stat().st_size}B" if entry.is_file() else ""
                    lines.append(f"{prefix} {entry.name}{size}")
            empty = f"(no files matching '{pattern}')" if pattern else "(empty directory)"
            return ToolResult("", self.name, "\n".join(sorted(lines)) or empty)
        except (OSError, RuntimeError, ValueError) as exc:
            return _error(str(exc))


# ---------------------------------------------------------------------------
# GrepTool
# ---------------------------------------------------------------------------


class GrepTool(Tool):
    """Search file contents with regex."""

    @property
    def name(self) -> str:
        return "grep"

    @property
    def description(self) -> str:
        return (
            "Search file contents using a regex pattern. "
            "Returns matching lines with line numbers."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Regex pattern to search for",
                },
                "path": {
                    "type": "string",
                    "description": "Relative file or directory path",
                },
                "output_limit": {
                    "type": "integer",
                    "description": "Max number of matches to return",
                    "default": 50,
                },
            },
            "required": ["pattern", "path"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        pattern_str = arguments.get("pattern", "")
        rel = arguments.get("path", "")
        limit = int(arguments.get("output_limit", 50))
        target = _resolve(ctx.workspace, rel)
        if target is None:
            return _error("Path escapes workspace.")
        try:
            compiled = re.compile(pattern_str)
        except re.error as exc:
            return _error(f"Invalid regex: {exc}")

        try:
            results: list[str] = []
            if target.is_file():
                text = target.read_text(encoding="utf-8", errors="replace")
                for i, line in enumerate(text.splitlines(), 1):
                    if compiled.search(line):
                        results.append(f"{rel}:{i}: {line}")
                        if len(results) >= limit:
                            break
            elif target.is_dir():
                for file_path in target.rglob("*"):
                    if not file_path.is_file():
                        continue
                    try:
                        file_path.resolve().relative_to(ctx.workspace.resolve())
                    except ValueError:
                        continue
                    try:
                        text = file_path.read_text(encoding="utf-8", errors="replace")
                        rel_path = str(file_path.relative_to(ctx.workspace))
                        for i, line in enumerate(text.splitlines(), 1):
                            if compiled.search(line):
                                results.append(f"{rel_path}:{i}: {line}")
                                if len(results) >= limit:
                                    break
                    except (UnicodeDecodeError, OSError):
                        continue
                    if len(results) >= limit:
                        break
            else:
                return _error(f"Path not found: {rel}")

            output = "\n".join(results) if results else f"(no matches for '{pattern_str}')"
            if len(results) >= limit:
                output += f"\n\n... (limited to {limit} matches)"
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=output,
                is_error=False,
            )
        except Exception as exc:
            return _error(str(exc))
