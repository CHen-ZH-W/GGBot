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
from ggbot.tools.file_tool import ApplyPatchTool, GrepTool, ListFilesTool, ReadFileTool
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


@pytest.mark.asyncio
async def test_mutation_gate_is_shared_across_sessions_and_scoped_views(tmp_path):
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []

    class Probe(Tool):
        name = "probe"
        description = "mutation probe"
        parameters = {"type": "object", "properties": {}}

        async def execute(self, arguments, ctx):
            calls.append(ctx.session_key)
            entered.set()
            await release.wait()
            return ToolResult(tool_call_id="", name=self.name, output="ok")

    registry = ToolRegistry()
    registry.register(Probe())
    first = asyncio.create_task(registry.execute(ToolCall("a", "probe", {}), ToolContext(tmp_path, session_key="a")))
    await entered.wait()
    cancelled = False
    second = asyncio.create_task(registry.scoped({"probe"}).execute(
        ToolCall("b", "probe", {}),
        ToolContext(tmp_path, session_key="b", should_stop=lambda: cancelled),
    ))
    await asyncio.sleep(0)
    assert calls == ["a"]
    cancelled = True
    release.set()
    _, result = await asyncio.wait_for(asyncio.gather(first, second), 1)
    assert calls == ["a"]
    assert result.is_error and "cancelled" in result.output
    assert result.tool_call_id == "b"


@pytest.mark.asyncio
async def test_read_only_tools_remain_parallel(tmp_path):
    both_entered, release = asyncio.Event(), asyncio.Event()
    count = 0

    class Reader(Tool):
        name = "reader"
        description = "reader probe"
        parameters = {"type": "object", "properties": {}}
        read_only = True

        async def execute(self, arguments, ctx):
            nonlocal count
            count += 1
            if count == 2:
                both_entered.set()
            await release.wait()
            return ToolResult(tool_call_id="", name=self.name, output="ok")

    registry = ToolRegistry()
    registry.register(Reader())
    tasks = [asyncio.create_task(registry.execute(
        ToolCall(str(index), "reader", {}), ToolContext(tmp_path, session_key=str(index))
    )) for index in range(2)]
    try:
        await asyncio.wait_for(both_entered.wait(), 1)
    finally:
        release.set()
        await asyncio.gather(*tasks)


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
        tc = ToolCall(id="c1", name="read_file", arguments={})
        ok, err = registry.validate(tc)
        assert ok is False
        assert "validation" in err.lower()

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


class TestCreateFile:
    @pytest.mark.asyncio
    async def test_write_file(self, ctx: ToolContext):
        tool = ApplyPatchTool()
        result = await tool.execute({"path": "new.txt", "content": "data"}, ctx)
        assert not result.is_error
        assert (ctx.workspace / "new.txt").read_text() == "data"


class TestExactEdit:
    @pytest.mark.asyncio
    async def test_edit_file(self, ctx: ToolContext):
        tool = ApplyPatchTool()
        (ctx.workspace / "edit.txt").write_text("hello world")
        result = await tool.execute(
            {"path": "edit.txt", "old_text": "world", "new_text": "universe"}, ctx
        )
        assert not result.is_error
        assert (ctx.workspace / "edit.txt").read_text() == "hello universe"

    @pytest.mark.asyncio
    async def test_edit_file_old_text_not_found(self, ctx: ToolContext):
        tool = ApplyPatchTool()
        (ctx.workspace / "edit.txt").write_text("hello")
        result = await tool.execute(
            {"path": "edit.txt", "old_text": "missing", "new_text": "x"}, ctx
        )
        assert result.is_error
        assert "not found" in result.output.lower()


class TestListFilesTool:
    @pytest.mark.asyncio
    async def test_list_dir(self, ctx: ToolContext):
        tool = ListFilesTool()
        (ctx.workspace / "file.txt").touch()
        (ctx.workspace / "subdir").mkdir()
        result = await tool.execute({"path": "."}, ctx)
        assert not result.is_error
        assert "[D] subdir" in result.output
        assert "[F] file.txt" in result.output

    @pytest.mark.asyncio
    async def test_find_files(self, ctx: ToolContext):
        tool = ListFilesTool()
        (ctx.workspace / "a.py").touch()
        (ctx.workspace / "b.txt").touch()
        (ctx.workspace / "sub" / "c.py").mkdir(parents=True)
        (ctx.workspace / "sub" / "c.py" / "__init__.py").touch()
        result = await tool.execute({"pattern": "*.py"}, ctx)
        assert not result.is_error
        assert "a.py" in result.output
        assert str(Path("sub/c.py/__init__.py")) in result.output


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
        # A headerless patch must match one complete block, including deletions.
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
    @pytest.mark.asyncio
    async def test_configured_loader_enforces_shell_blocklist(self, ctx):
        config = ToolConfig(enabled=["shell"], shell_blocklist=["echo"])
        tools = load_builtin_tools(config)
        assert [tool.name for tool in tools] == ["exec"]
        for command in ("echo blocked", "'echo' blocked", 'e"ch"o blocked'):
            result = await tools[0].execute({"command": command}, ctx)
            assert result.is_error and "blocked" in result.output

    @pytest.mark.asyncio
    async def test_shell_allowlist_executes_argv_and_rejects_composition(self, ctx, monkeypatch):
        from ggbot.tools import exec_tool

        started = []
        monkeypatch.setattr(exec_tool, "_start_command", lambda command, **kw: started.append(command))
        async def collect(proc, **kwargs):
            return exec_tool._CommandOutcome(returncode=0, stdout=b"ok", stderr=b"")
        monkeypatch.setattr(exec_tool, "_collect_command", collect)
        tool = ExecTool(ToolConfig(shell_allowlist=["git status"]))
        assert not (await tool.execute({"command": "git status --short"}, ctx)).is_error
        assert started == [["git", "status", "--short"]]
        for command in ("git reset --hard", "git status; echo bad", "git status $(echo bad)",
                        "git status >output", "git status\necho bad", "git status && echo bad"):
            assert (await tool.execute({"command": command}, ctx)).is_error
        assert len(started) == 1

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
    async def test_web_search_citation_uses_the_original_source(self, ctx, monkeypatch):
        import httpx

        body = ('<tr><a href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fstudy">A study</a>'
                '<td class="result-snippet">Quoted finding.</td></tr>')

        async def get(client, url, **kwargs):
            return httpx.Response(200, request=httpx.Request("GET", url), text=body)

        monkeypatch.setattr(httpx.AsyncClient, "get", get)
        result = await WebSearchTool().execute({"query": "study"}, ctx)
        assert not result.is_error and "Source [1]" in result.output
        source = ctx.citation_metadata("A result [1].")["citations"]["1"]
        assert source["url"] == "https://example.org/study" and source["excerpt"] == "Quoted finding."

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
        tc = ToolCall(id="c1", name="apply_patch", arguments={"path": "x.txt"})
        result = await registry.execute(tc, ctx)
        assert result.is_error
        assert "validation" in result.output.lower() or "required" in result.output.lower()


# ---------------------------------------------------------------------------
# Built-in tool loading
# ---------------------------------------------------------------------------

class TestBuiltinToolLoading:
    def test_enabled_groups_and_exact_names(self):
        assert load_builtin_tools(ToolConfig(enabled=[])) == []
        assert {tool.name for tool in load_builtin_tools(ToolConfig(enabled=["web"]))} == {
            "web_search", "web_fetch", "web_download",
        }
        assert [tool.name for tool in load_builtin_tools(ToolConfig(enabled=["read_file"]))] == ["read_file"]

    def test_load_builtin_tools(self):
        tools = load_builtin_tools()
        names = {t.name for t in tools}
        assert "read_file" in names
        assert "apply_patch" in names
        assert not names.intersection({"write_file", "edit_file", "list_dir", "find_files"})
        assert "exec" in names
        assert "web_search" in names
        assert "web_fetch" in names


async def test_native_schema_is_strict_and_execution_receives_validated_values(tmp_path):
    class Capture(Tool):
        name = "capture"
        description = "Capture validated fields."
        parameters = {"type": "object", "properties": {
            "rows": {"type": "array", "items": {"type": "object", "properties": {
                "count": {"type": "integer"}, "metadata": {"type": "object"},
            }}},
        }}

        async def execute(self, arguments, ctx):
            self.captured = arguments
            return ToolResult("", self.name, "saved")

    registry = ToolRegistry()
    capture = Capture()
    registry.register(capture)
    schema = registry.get_schemas()[0]["parameters"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["rows"]["items"]["additionalProperties"] is False
    assert "additionalProperties" not in capture.parameters
    for payload in ({"typo": 1}, {"rows": [{"typo": True}]}):
        result = await registry.execute(ToolCall("id", capture.name, payload), ToolContext(tmp_path))
        assert result.is_error and result.tool_call_id == "id"
    assert not hasattr(capture, "captured")
    raw = {"rows": [{"count": "3", "metadata": {"notes": 1}}]}
    result = await registry.execute(ToolCall("ok", capture.name, raw), ToolContext(tmp_path))
    assert not result.is_error
    assert raw["rows"][0]["count"] == "3"
    assert capture.captured == {"rows": [{"count": 3, "metadata": {"notes": 1}}]}


def test_remote_mcp_tool_preserves_open_schema():
    from ggbot.tools.mcp_client import MCPToolProxy

    schema = {"type": "object", "properties": {"id": {"type": "string"}}}
    proxy = MCPToolProxy(MagicMock(), "mcp_demo_lookup", "demo", {"inputSchema": schema})
    registry = ToolRegistry()
    registry.register(proxy)
    assert registry.get_schemas()[0]["parameters"] == schema
    assert registry.validate(ToolCall("invoke", proxy.name, {"extra": "permitted"}))[0]


async def test_execution_rechecks_scope_and_cancellation(registry, tmp_path):
    write = ToolCall("id", "apply_patch", {"path": "new.txt", "content": "test"})
    stop = asyncio.Event()
    stop.set()
    for context in (ToolContext(tmp_path, stop_event=stop), ToolContext(tmp_path, mutation_scope="invalid"),
                    ToolContext(tmp_path, managed_run=True)):
        assert (await registry.execute(write, context)).is_error
    assert not (tmp_path / "new.txt").exists()
