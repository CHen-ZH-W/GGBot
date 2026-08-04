"""Tests for ggbot.tools"""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from ggbot.bus.events import ToolCall, ToolResult
from ggbot.config import ToolConfig
from ggbot.tools.base import Tool, ToolContext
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
from ggbot.tools.loader import load_builtin_tools
from ggbot.tools.registry import ToolRegistry, _coerce_argument
from ggbot.tools.web_tool import WebFetchTool, WebSearchTool


@pytest.fixture
def registry(tmp_path: Path) -> ToolRegistry:
    reg = ToolRegistry()
    reg.register_many(load_builtin_tools())
    return reg


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    return ToolContext(workspace=tmp_path, channel="cli", session_key="cli:t1")


# ---------------------------------------------------------------------------
# Coercion
# ---------------------------------------------------------------------------

class TestCoercion:
    def test_string_to_int(self):
        assert _coerce_argument("42", "integer") == 42

    def test_string_to_float(self):
        assert _coerce_argument("3.14", "number") == 3.14

    def test_string_to_bool_true(self):
        assert _coerce_argument("true", "boolean") is True
        assert _coerce_argument("yes", "boolean") is True

    def test_string_to_bool_false(self):
        assert _coerce_argument("false", "boolean") is False
        assert _coerce_argument("0", "boolean") is False

    def test_already_correct_type(self):
        assert _coerce_argument(42, "integer") == 42
        assert _coerce_argument(True, "boolean") is True

    def test_none_for_null(self):
        assert _coerce_argument(None, ["string", "null"]) is None


# ---------------------------------------------------------------------------
# Registry validation
# ---------------------------------------------------------------------------

class TestRegistryValidation:
    def test_valid_call(self, registry: ToolRegistry):
        tc = ToolCall(id="c1", name="read_file", arguments={"path": "x.txt"})
        ok, err = registry.validate(tc)
        assert ok is True
        assert err is None

    def test_missing_required(self, registry: ToolRegistry):
        tc = ToolCall(id="c1", name="write_file", arguments={"path": "x.txt"})
        ok, err = registry.validate(tc)
        assert ok is False
        assert "required" in err.lower() or "content" in err.lower()

    def test_type_coercion(self, registry: ToolRegistry):
        tc = ToolCall(id="c1", name="read_file", arguments={"path": "x.txt", "offset": "10", "limit": "50"})
        ok, err = registry.validate(tc)
        assert ok is True

    def test_unknown_tool(self, registry: ToolRegistry):
        tc = ToolCall(id="c1", name="nonexistent", arguments={})
        ok, err = registry.validate(tc)
        assert ok is False
        assert "not available" in err

    def test_schemas_sorted(self, registry: ToolRegistry):
        schemas = registry.get_schemas()
        names = [s["name"] for s in schemas]
        assert names == sorted(names)

    def test_register_plugin(self, registry: ToolRegistry):
        class MyTool(Tool):
            @property
            def name(self):
                return "my_tool"
            @property
            def description(self):
                return "test"
            @property
            def parameters(self):
                return {"type": "object", "properties": {}}
            async def execute(self, args, ctx):
                return ToolResult(tool_call_id="", name="", output="ok", is_error=False)

        registry.register(MyTool())
        assert "my_tool" in registry.list_tools()


# ---------------------------------------------------------------------------
# File tools
# ---------------------------------------------------------------------------

class TestReadFileTool:
    @pytest.mark.asyncio
    async def test_read_file(self, ctx: ToolContext):
        tool = ReadFileTool()
        (ctx.workspace / "hello.txt").write_text("hello world")
        result = await tool.execute({"path": "hello.txt"}, ctx)
        assert result.output == "hello world"
        assert not result.is_error

    @pytest.mark.asyncio
    async def test_read_file_not_found(self, ctx: ToolContext):
        tool = ReadFileTool()
        result = await tool.execute({"path": "missing.txt"}, ctx)
        assert result.is_error
        assert "not found" in result.output.lower()

    @pytest.mark.asyncio
    async def test_read_file_escape_workspace(self, ctx: ToolContext):
        tool = ReadFileTool()
        result = await tool.execute({"path": "../outside.txt"}, ctx)
        assert result.is_error
        assert "escapes" in result.output.lower()

    @pytest.mark.asyncio
    async def test_read_file_with_offset_limit(self, ctx: ToolContext):
        tool = ReadFileTool()
        (ctx.workspace / "multi.txt").write_text("line1\nline2\nline3\nline4")
        result = await tool.execute({"path": "multi.txt", "offset": "1", "limit": "2"}, ctx)
        assert "line2" in result.output
        assert "line3" in result.output
        assert "line1" not in result.output


class TestWriteFileTool:
    @pytest.mark.asyncio
    async def test_write_file(self, ctx: ToolContext):
        tool = WriteFileTool()
        result = await tool.execute({"path": "new.txt", "content": "data"}, ctx)
        assert not result.is_error
        assert (ctx.workspace / "new.txt").read_text() == "data"


class TestEditFileTool:
    @pytest.mark.asyncio
    async def test_edit_file(self, ctx: ToolContext):
        tool = EditFileTool()
        (ctx.workspace / "edit.txt").write_text("hello world")
        result = await tool.execute(
            {"path": "edit.txt", "old_text": "world", "new_text": "universe"}, ctx
        )
        assert not result.is_error
        assert (ctx.workspace / "edit.txt").read_text() == "hello universe"

    @pytest.mark.asyncio
    async def test_edit_file_old_text_not_found(self, ctx: ToolContext):
        tool = EditFileTool()
        (ctx.workspace / "edit.txt").write_text("hello")
        result = await tool.execute(
            {"path": "edit.txt", "old_text": "missing", "new_text": "x"}, ctx
        )
        assert result.is_error
        assert "not found" in result.output.lower()


class TestListDirTool:
    @pytest.mark.asyncio
    async def test_list_dir(self, ctx: ToolContext):
        tool = ListDirTool()
        (ctx.workspace / "file.txt").touch()
        (ctx.workspace / "subdir").mkdir()
        result = await tool.execute({"path": "."}, ctx)
        assert not result.is_error
        assert "[D] subdir" in result.output
        assert "[F] file.txt" in result.output


class TestFindFilesTool:
    @pytest.mark.asyncio
    async def test_find_files(self, ctx: ToolContext):
        tool = FindFilesTool()
        (ctx.workspace / "a.py").touch()
        (ctx.workspace / "b.txt").touch()
        (ctx.workspace / "sub" / "c.py").mkdir(parents=True)
        (ctx.workspace / "sub" / "c.py" / "__init__.py").touch()
        result = await tool.execute({"pattern": "*.py"}, ctx)
        assert not result.is_error
        assert "a.py" in result.output
        # rglob results may vary by order, just check no error


class TestGrepTool:
    @pytest.mark.asyncio
    async def test_grep_file(self, ctx: ToolContext):
        tool = GrepTool()
        (ctx.workspace / "src.txt").write_text("apple\nbanana\napricot")
        result = await tool.execute({"pattern": "^ap", "path": "src.txt"}, ctx)
        assert not result.is_error
        assert "apple" in result.output
        assert "apricot" in result.output
        assert "banana" not in result.output

    @pytest.mark.asyncio
    async def test_grep_limit(self, ctx: ToolContext):
        tool = GrepTool()
        (ctx.workspace / "many.txt").write_text("match\n" * 100)
        result = await tool.execute(
            {"pattern": "match", "path": "many.txt", "output_limit": "5"}, ctx
        )
        assert not result.is_error
        assert "limited to 5" in result.output

    @pytest.mark.asyncio
    async def test_grep_invalid_regex(self, ctx: ToolContext):
        tool = GrepTool()
        result = await tool.execute({"pattern": "[invalid", "path": "."}, ctx)
        assert result.is_error
        assert "Invalid regex" in result.output


class TestApplyPatchTool:
    @pytest.mark.asyncio
    async def test_apply_patch(self, ctx: ToolContext):
        tool = ApplyPatchTool()
        (ctx.workspace / "patch.txt").write_text(
            "line1\nline2\nline3\nline4\nline5"
        )
        # Patch with enough context lines (need >=2 matching context lines)
        patch = (
            " line1\n"
            " line2\n"
            "-line3\n"
            "+line3_modified\n"
            " line4\n"
            " line5\n"
        )
        result = await tool.execute({"path": "patch.txt", "patch": patch}, ctx)
        assert not result.is_error
        content = (ctx.workspace / "patch.txt").read_text()
        assert "line3_modified" in content


# ---------------------------------------------------------------------------
# Exec tool
# ---------------------------------------------------------------------------

class TestExecTool:
    def test_exec_echo(self, ctx: ToolContext):
        tool = ExecTool()
        result = asyncio.run(tool.execute({"command": "echo hello"}, ctx))
        assert not result.is_error
        assert "hello" in result.output

    def test_exec_blocked_command(self, ctx: ToolContext):
        config = ToolConfig()
        config.shell_blocklist = ["rm -rf /"]
        tool = ExecTool(config=config)
        # Commands containing the exact blocklist pattern are blocked (safety)
        result = asyncio.run(tool.execute({"command": "rm -rf /tmp/test"}, ctx))
        assert result.is_error
        lowered = result.output.lower()
        assert "blocked" in lowered or "dangerous" in lowered

    def test_exec_blocks_exact_blocklist(self, ctx: ToolContext):
        config = ToolConfig()
        config.shell_blocklist = ["dangerous_cmd"]
        tool = ExecTool(config=config)
        result = asyncio.run(tool.execute({"command": "dangerous_cmd --flag"}, ctx))
        assert result.is_error
        assert "blocked" in result.output.lower()

    def test_exec_blocks_fork_bomb(self, ctx: ToolContext):
        tool = ExecTool()
        result = asyncio.run(tool.execute({"command": ":(){ :|:& };:"}, ctx))
        assert result.is_error

    def test_exec_empty(self, ctx: ToolContext):
        tool = ExecTool()
        result = asyncio.run(tool.execute({"command": ""}, ctx))
        assert result.is_error
        assert result.output

    def test_exec_timeout_cleans_process_tree_and_keeps_error(self, ctx: ToolContext):
        tool = ExecTool()
        command = (
            "ping -n 6 127.0.0.1 >NUL"
            if os.name == "nt"
            else "(sleep 2; echo orphan > timeout-orphan.txt) & wait"
        )

        result = asyncio.run(tool.execute({"command": command, "timeout": 1}, ctx))
        if os.name != "nt":
            time.sleep(1.5)

        assert result.is_error
        assert "timed out after 1 seconds" in result.output
        assert "process tree was terminated" in result.output
        assert "cmd.exe" in result.output or "/bin/sh" in result.output
        assert not (ctx.workspace / "timeout-orphan.txt").exists()

    def test_exec_blank_exception_is_named(self, ctx: ToolContext, monkeypatch):
        import ggbot.tools.exec_tool as exec_module

        def fail(*args, **kwargs):
            raise ProcessLookupError()

        monkeypatch.setattr(exec_module, "_start_command", fail)
        result = asyncio.run(ExecTool().execute({"command": "echo ignored"}, ctx))

        assert result.is_error
        assert "ProcessLookupError" in result.output
        assert result.output.strip()

    def test_exec_description_declares_actual_shell(self):
        description = ExecTool().description
        assert "Windows uses cmd.exe" in description
        assert "Linux/macOS use /bin/sh" in description


# ---------------------------------------------------------------------------
# Web tools (mocked)
# ---------------------------------------------------------------------------

class TestWebTools:
    @pytest.mark.asyncio
    async def test_web_fetch_blocked_internal(self, ctx: ToolContext):
        tool = WebFetchTool()
        result = await tool.execute({"url": "http://localhost:8080/admin"}, ctx)
        assert result.is_error
        assert "SSRF" in result.output or "blocked" in result.output.lower()

    @pytest.mark.asyncio
    async def test_web_fetch_bad_scheme(self, ctx: ToolContext):
        tool = WebFetchTool()
        result = await tool.execute({"url": "ftp://example.com/file"}, ctx)
        assert result.is_error

    @pytest.mark.asyncio
    async def test_web_search_empty_query(self, ctx: ToolContext):
        tool = WebSearchTool()
        result = await tool.execute({"query": ""}, ctx)
        assert result.is_error

    def test_web_fetch_follows_safe_redirect(self, ctx: ToolContext):
        class FakeURL:
            def __init__(self, url: str) -> None:
                self.url = url

            def join(self, location: str) -> str:
                return location

            def __str__(self) -> str:
                return self.url

        class FakeRequest:
            def __init__(self, url: str) -> None:
                self.url = FakeURL(url)

        class FakeResponse:
            def __init__(
                self,
                *,
                url: str,
                text: str = "",
                redirect_to: str | None = None,
            ) -> None:
                self.request = FakeRequest(url)
                self.text = text
                self.headers = {"content-type": "text/plain"}
                if redirect_to:
                    self.headers["location"] = redirect_to
                self._redirect_to = redirect_to

            @property
            def is_redirect(self) -> bool:
                return self._redirect_to is not None

            @property
            def next_request(self) -> FakeRequest | None:
                if self._redirect_to is None:
                    return None
                return FakeRequest(self._redirect_to)

            def raise_for_status(self) -> None:
                return None

        class FakeAsyncClient:
            def __init__(self, *args, **kwargs) -> None:
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb) -> None:
                return None

            async def get(self, url: str, headers: dict[str, str]):
                return FakeResponse(url=url, redirect_to="https://example.test/final")

            async def send(self, request: FakeRequest):
                return FakeResponse(url=str(request.url), text="redirect ok")

        with (
            patch("ggbot.tools.web_tool._is_blocked_host", return_value=False),
            patch("ggbot.tools.web_tool.httpx.AsyncClient", FakeAsyncClient),
        ):
            result = asyncio.run(WebFetchTool().execute({"url": "https://example.test/start"}, ctx))

        assert not result.is_error
        assert "redirect ok" in result.output


# ---------------------------------------------------------------------------
# Tool result recovery messages
# ---------------------------------------------------------------------------

class TestToolErrorRecovery:
    @pytest.mark.asyncio
    async def test_error_readable(self, registry: ToolRegistry, ctx: ToolContext):
        tc = ToolCall(id="c1", name="read_file", arguments={"path": "missing.txt"})
        result = await registry.execute(tc, ctx)
        assert result.is_error
        # Should be a human-readable message, not a raw traceback
        assert "not found" in result.output.lower() or "not available" in result.output.lower()

    @pytest.mark.asyncio
    async def test_validation_error_readable(self, registry: ToolRegistry, ctx: ToolContext):
        tc = ToolCall(id="c1", name="write_file", arguments={"path": "x.txt"})
        result = await registry.execute(tc, ctx)
        assert result.is_error
        assert "validation" in result.output.lower() or "required" in result.output.lower()


# ---------------------------------------------------------------------------
# Plugin discovery (mocked)
# ---------------------------------------------------------------------------

class TestPluginDiscovery:
    def test_load_builtin_tools(self):
        tools = load_builtin_tools()
        names = {t.name for t in tools}
        assert "read_file" in names
        assert "write_file" in names
        assert "exec" in names
        assert "web_search" in names
        assert "web_fetch" in names

    @patch("ggbot.tools.loader.entry_points")
    def test_load_plugin_tools(self, mock_entry_points):
        mock_ep = MagicMock()
        mock_ep.name = "demo_plugin"

        class DemoTool(Tool):
            @property
            def name(self):
                return "demo"
            @property
            def description(self):
                return "demo"
            @property
            def parameters(self):
                return {"type": "object", "properties": {}}
            async def execute(self, args, ctx):
                return ToolResult(tool_call_id="", name="", output="", is_error=False)

        mock_ep.load.return_value = lambda: DemoTool()
        mock_entry_points.return_value = [mock_ep]

        from ggbot.tools.loader import load_plugin_tools
        plugins = load_plugin_tools()
        assert len(plugins) == 1
        assert plugins[0].name == "demo"

    @patch("ggbot.tools.loader.entry_points")
    def test_load_plugin_list(self, mock_entry_points):
        mock_ep = MagicMock()
        mock_ep.name = "multi_plugin"

        class A(Tool):
            @property
            def name(self):
                return "a"
            @property
            def description(self):
                return ""
            @property
            def parameters(self):
                return {"type": "object", "properties": {}}
            async def execute(self, args, ctx):
                return ToolResult(tool_call_id="", name="", output="", is_error=False)

        mock_ep.load.return_value = lambda: [A(), A()]
        mock_entry_points.return_value = [mock_ep]

        from ggbot.tools.loader import load_plugin_tools
        plugins = load_plugin_tools()
        assert len(plugins) == 2
