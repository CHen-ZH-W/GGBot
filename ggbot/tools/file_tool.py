"""File-system tools — read, write, list, search and patch files inside the workspace."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ggbot.bus.events import ToolResult
from ggbot.tools.base import Tool, ToolContext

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

    @property
    def name(self) -> str:
        return "read_file"

    @property
    def description(self) -> str:
        return (
            "Read the full contents of a text file. "
            "The path must be relative to the workspace."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path inside the workspace",
                },
                "offset": {
                    "type": "integer",
                    "description": "Line offset to start reading (0-based)",
                    "default": 0,
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of lines to read",
                    "default": 200,
                },
            },
            "required": ["path"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        rel = arguments.get("path", "")
        offset = int(arguments.get("offset", 0))
        limit = int(arguments.get("limit", 200))
        target = _resolve(ctx.workspace, rel)
        if target is None:
            return _error("Path escapes workspace.")
        try:
            lines = target.read_text(encoding="utf-8").splitlines()
            if offset >= len(lines):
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
# WriteFileTool
# ---------------------------------------------------------------------------


class WriteFileTool(Tool):
    """Write (overwrite) a file inside the workspace."""

    @property
    def name(self) -> str:
        return "write_file"

    @property
    def description(self) -> str:
        return (
            "Write text to a file. Creates parent directories if needed. "
            "The path must be relative to the workspace."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path inside the workspace",
                },
                "content": {"type": "string", "description": "Text to write"},
            },
            "required": ["path", "content"],
        }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        rel = arguments.get("path", "")
        content = arguments.get("content", "")
        target = _resolve(ctx.workspace, rel)
        if target is None:
            return _error("Path escapes workspace.")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=f"Written {len(content)} characters to {rel}",
                is_error=False,
            )
        except Exception as exc:
            return _error(str(exc))


# ---------------------------------------------------------------------------
# EditFileTool
# ---------------------------------------------------------------------------


class EditFileTool(Tool):
    """Replace occurrences of old_text with new_text in a file."""

    @property
    def name(self) -> str:
        return "edit_file"

    @property
    def description(self) -> str:
        return (
            "Replace occurrences of old_text with new_text in a file. "
            "If old_text is not found, returns an error."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path inside the workspace",
                },
                "old_text": {
                    "type": "string",
                    "description": "Text to search for",
                },
                "new_text": {
                    "type": "string",
                    "description": "Text to replace with",
                },
            },
            "required": ["path", "old_text", "new_text"],
        }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        rel = arguments.get("path", "")
        old_text = arguments.get("old_text", "")
        new_text = arguments.get("new_text", "")
        target = _resolve(ctx.workspace, rel)
        if target is None:
            return _error("Path escapes workspace.")
        try:
            content = target.read_text(encoding="utf-8")
            if old_text not in content:
                return _error(
                    f"old_text not found in {rel}. "
                    f"Consider reading the file first to confirm the exact text."
                )
            new_content = content.replace(old_text, new_text, 1)
            target.write_text(new_content, encoding="utf-8")
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=f"Edited {rel}: replaced 1 occurrence",
                is_error=False,
            )
        except FileNotFoundError:
            return _error(f"File not found: {rel}")
        except Exception as exc:
            return _error(str(exc))


# ---------------------------------------------------------------------------
# ApplyPatchTool
# ---------------------------------------------------------------------------


class ApplyPatchTool(Tool):
    """Apply a unified diff patch to a file."""

    @property
    def name(self) -> str:
        return "apply_patch"

    @property
    def description(self) -> str:
        return (
            "Apply a patch (in unified diff format) to a file. "
            "The patch must include at least 2 lines of context."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path inside the workspace",
                },
                "patch": {
                    "type": "string",
                    "description": "Unified diff patch text",
                },
            },
            "required": ["path", "patch"],
        }

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        rel = arguments.get("path", "")
        patch = arguments.get("patch", "")
        target = _resolve(ctx.workspace, rel)
        if target is None:
            return _error("Path escapes workspace.")
        try:
            content = target.read_text(encoding="utf-8")
            # Simple patch: find "- old" / "+ new" lines
            lines = content.splitlines()
            patch_lines = patch.splitlines()
            result_lines: list[str] = []
            i = 0
            patch_applied = False
            while i < len(lines):
                # Try to find a matching context block
                matched = False
                for start in range(len(patch_lines)):
                    if patch_lines[start].startswith("---") or patch_lines[start].startswith("+++"):
                        continue
                    if patch_lines[start].startswith("@@"):
                        continue
                    # Simple heuristic: look for context line match
                    if patch_lines[start].startswith(" ") and patch_lines[start][1:] == lines[i]:
                        # Found potential context match
                        context_len = 0
                        j = start
                        while j < len(patch_lines) and patch_lines[j].startswith(" "):
                            if i + context_len < len(lines) and patch_lines[j][1:] == lines[i + context_len]:
                                context_len += 1
                                j += 1
                            else:
                                break
                        if context_len >= 2:  # enough context
                            # Apply patch
                            patch_idx = start
                            line_idx = i
                            while patch_idx < len(patch_lines):
                                pl = patch_lines[patch_idx]
                                if pl.startswith(" "):
                                    result_lines.append(pl[1:])
                                    line_idx += 1
                                elif pl.startswith("-"):
                                    line_idx += 1
                                elif pl.startswith("+"):
                                    result_lines.append(pl[1:])
                                else:
                                    break
                                patch_idx += 1
                            i = line_idx
                            patch_applied = True
                            matched = True
                            break
                if not matched:
                    result_lines.append(lines[i])
                    i += 1

            if not patch_applied:
                return _error("Could not apply patch: context mismatch")

            target.write_text("\n".join(result_lines), encoding="utf-8")
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output=f"Patch applied to {rel}",
                is_error=False,
            )
        except FileNotFoundError:
            return _error(f"File not found: {rel}")
        except Exception as exc:
            return _error(str(exc))


# ---------------------------------------------------------------------------
# ListDirTool
# ---------------------------------------------------------------------------


class ListDirTool(Tool):
    """List files and directories inside a workspace path."""

    @property
    def name(self) -> str:
        return "list_dir"

    @property
    def description(self) -> str:
        return "List files and subdirectories in a workspace directory."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative directory path (default: root)",
                    "default": ".",
                },
            },
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        rel = arguments.get("path", ".")
        target = _resolve(ctx.workspace, rel)
        if target is None:
            return _error("Path escapes workspace.")
        try:
            entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            lines: list[str] = []
            for entry in entries:
                prefix = "[D]" if entry.is_dir() else "[F]"
                size = ""
                if entry.is_file():
                    try:
                        size = f" {entry.stat().st_size}B"
                    except OSError:
                        pass
                lines.append(f"{prefix} {entry.name}{size}")
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output="\n".join(lines) or "(empty directory)",
                is_error=False,
            )
        except FileNotFoundError:
            return _error(f"Directory not found: {rel}")
        except Exception as exc:
            return _error(str(exc))


# ---------------------------------------------------------------------------
# FindFilesTool
# ---------------------------------------------------------------------------


class FindFilesTool(Tool):
    """Find files by glob pattern inside the workspace."""

    @property
    def name(self) -> str:
        return "find_files"

    @property
    def description(self) -> str:
        return "Find files matching a glob pattern (e.g. '*.py', 'src/**/*.js')."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Glob pattern to match",
                },
                "path": {
                    "type": "string",
                    "description": "Relative directory to search in",
                    "default": ".",
                },
            },
            "required": ["pattern"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        pattern = arguments.get("pattern", "")
        rel = arguments.get("path", ".")
        target = _resolve(ctx.workspace, rel)
        if target is None:
            return _error("Path escapes workspace.")
        try:
            matches: list[str] = []
            for p in target.rglob(pattern):
                try:
                    p.relative_to(ctx.workspace.resolve())
                    matches.append(str(p.relative_to(ctx.workspace)))
                except ValueError:
                    pass
            matches.sort()
            return ToolResult(
                tool_call_id="",
                name=self.name,
                output="\n".join(matches) or f"(no files matching '{pattern}')",
                is_error=False,
            )
        except Exception as exc:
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
                        file_path.relative_to(ctx.workspace.resolve())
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
