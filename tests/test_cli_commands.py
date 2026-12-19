"""Tests for ggbot CLI argument parsing (unit level, no network)."""

from __future__ import annotations

import asyncio
import json
import os
import stat

import pytest

from ggbot.cli import build_parser, main


def test_gateway_builder_applies_tool_configuration(tmp_path, monkeypatch):
    import ggbot.cli as cli
    from ggbot.config import GGBotConfig
    from ggbot.tools.base import ToolContext

    config = GGBotConfig()
    config.tools.workspace = str(tmp_path / "workspace")
    config.tools.enabled = ["shell"]
    config.tools.shell_blocklist = ["echo"]
    config.research.enabled = False
    monkeypatch.setattr(cli, "load_config", lambda path: config)
    gateway, _ = cli._build_gateway()
    registry = gateway.agent_loop.tool_registry
    assert registry.get_tool("read_file") is None
    assert registry.get_tool("web_fetch") is None
    executor = registry.get_tool("exec")
    result = asyncio.run(executor.execute({"command": "echo blocked"}, ToolContext(config.workspace_path)))
    assert result.is_error and "blocked" in result.output


def test_provider_configuration_error_keeps_detail(monkeypatch, capsys):
    import ggbot.cli as cli
    from ggbot.config import GGBotConfig

    monkeypatch.setattr(cli, "load_config", lambda path: GGBotConfig())
    def fail(configs):
        raise ValueError("provider adapter is unavailable")
    monkeypatch.setattr(cli, "create_providers_from_configs", fail)
    with pytest.raises(SystemExit):
        cli._build_gateway()
    assert "provider adapter is unavailable" in capsys.readouterr().err


def test_cli_import_after_event_loop_has_closed():
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-B", "-c",
         "import asyncio; asyncio.run(asyncio.sleep(0)); import ggbot.cli"],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("during_startup", [False, True])
def test_signal_runs_gateway_shutdown_and_exits(tmp_path, monkeypatch, capsys, during_startup):
    import signal
    from types import SimpleNamespace

    import ggbot.channels.http_channel as http_channel
    import ggbot.cli as cli
    from ggbot.config import GGBotConfig

    loop = asyncio.new_event_loop()
    handlers = {}
    calls = []
    workers = []
    timed_out = []
    config = GGBotConfig()
    config.tools.workspace = str(tmp_path)
    config.research.enabled = False

    class Gateway:
        agent_loop = SimpleNamespace(register_callbacks=lambda **kwargs: None)

        def register_channel(self, channel):
            pass

        async def start(self):
            calls.append("start")
            workers.append(asyncio.create_task(asyncio.Event().wait()))
            callback, args = handlers[signal.SIGTERM if during_startup else signal.SIGINT]
            loop.call_soon(callback, *args)
            if during_startup:
                await asyncio.Event().wait()

        async def stop(self):
            calls.append("checkpoint_batches")
            # The signal handler must leave worker shutdown to the owner.
            assert not workers[0].cancelled()
            callback, args = handlers[signal.SIGINT]
            loop.call_soon(callback, *args)
            await asyncio.sleep(0)
            workers[0].cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            calls.append("stop")

    def emergency_exit():
        timed_out.append(True)
        for task in asyncio.all_tasks(loop):
            task.cancel()

    loop.call_later(1, emergency_exit)
    monkeypatch.setattr(loop, "add_signal_handler", lambda sig, callback, *args: handlers.__setitem__(sig, (callback, args)))
    monkeypatch.setattr(cli.asyncio.events, "new_event_loop", lambda: loop)
    monkeypatch.setattr(cli, "_build_gateway", lambda path: (Gateway(), config))
    channel = SimpleNamespace(
        request_shutdown=lambda: calls.append("close_listener"),
        wait_closed=asyncio.Event().wait,
    )
    monkeypatch.setattr(http_channel, "HTTPChannel", lambda config: channel)
    assert cli.cmd_webui(cli.build_parser().parse_args([])) == 0
    assert calls == ["start", "close_listener", "checkpoint_batches", "stop"]
    assert capsys.readouterr().out.count("GGBot stopped.") == 1
    assert not timed_out
    assert loop.is_closed()


class TestCLIParser:
    def test_default_starts_webui(self):
        parser = build_parser()
        args = parser.parse_args([])
        assert args.host is None
        assert args.port is None
        assert args.version is False

    def test_webui_defaults(self):
        parser = build_parser()
        args = parser.parse_args([])
        assert args.port is None  # default from config
        assert args.host is None  # default from config

    def test_webui_custom_bind(self):
        parser = build_parser()
        args = parser.parse_args(["--host", "0.0.0.0", "--port", "9999", "--token", "abc"])
        assert args.host == "0.0.0.0"
        assert args.port == 9999
        assert args.token == "abc"

    def test_version_flag(self):
        parser = build_parser()
        args = parser.parse_args(["--version"])
        assert args.version is True

    def test_config_flag(self):
        parser = build_parser()
        args = parser.parse_args(["--config", "/custom/config.json", "--version"])
        assert args.config == "/custom/config.json"

    def test_config_discovery_flags(self):
        parser = build_parser()
        args = parser.parse_args(["--init-config", "--force"])
        assert args.init_config is True
        assert args.force is True

        args = parser.parse_args(["--print-config"])
        assert args.print_config is True


class TestCLIConfigCommands:
    def test_first_launch_matches_init_and_preserves_edits(self, tmp_path, monkeypatch):
        import ggbot.cli as cli
        from ggbot.config import load_config

        target = tmp_path / ".ggbot" / "config.json"
        monkeypatch.setattr(cli, "DEFAULT_CONFIG_PATH", target)
        monkeypatch.setenv("DEEPSEEK_API_KEY", "process-only")
        monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
        seen = []

        def capture(args):
            assert target.is_file()
            seen.append(load_config(args.config))
            return 0

        monkeypatch.setattr(cli, "cmd_webui", capture)
        assert main(["--print-config"]) == 0
        assert main(["--version"]) == 0
        assert not target.exists()
        assert main([]) == 0
        assert len(seen) == 1
        assert seen[0].default_provider.name == "deepseek"
        assert seen[0].default_provider.model == "deepseek-flash"
        assert seen[0].default_provider.reasoning_effort == "high"
        assert seen[0].default_provider.base_url == "https://api.deepseek.com"
        assert seen[0].default_provider.api_key is None
        assert "process-only" not in target.read_text()
        assert "unrelated" not in target.read_text()
        if os.name == "posix":
            assert stat.S_IMODE(target.stat().st_mode) == 0o600

        separate = tmp_path / "separate.json"
        assert main(["--config", str(separate), "--init-config"]) == 0
        assert len(seen) == 1
        assert separate.read_bytes() == target.read_bytes()
        target.write_text('{"api":{"port":9123}}')
        assert main([]) == 0
        assert seen[1].api.port == 9123
        assert target.read_text() == '{"api":{"port":9123}}'
        assert main(["--init-config", "--force"]) == 0
        assert target.read_bytes() == separate.read_bytes()

    def test_terminal_secret_is_hidden_and_only_prompted_once(self, tmp_path, monkeypatch, capsys):
        import ggbot.cli as cli
        import ggbot.config as config

        target = tmp_path / "config.json"
        monkeypatch.setattr(cli, "DEFAULT_CONFIG_PATH", target)
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        monkeypatch.setattr(config.os, "isatty", lambda fd: fd == 0)
        prompts = []

        def secret(prompt):
            prompts.append(prompt)
            return "local-test-secret"

        monkeypatch.setattr(config.getpass, "getpass", secret)
        assert main(["--init-config"]) == 0
        assert main(["--init-config"]) == 1
        monkeypatch.setattr(cli, "cmd_webui", lambda args: 0)
        assert main([]) == 0
        assert main(["--print-config"]) == 0
        assert len(prompts) == 1
        assert config.load_config(target).default_provider.api_key == "local-test-secret"
        output = capsys.readouterr()
        assert "local-test-secret" not in output.out + output.err
        assert "<redacted>" in output.out

    def test_init_config_writes_file(self, tmp_path, capsys):
        target = tmp_path / "config.json"

        exit_code = main(["--config", str(target), "--init-config"])

        assert exit_code == 0
        assert target.exists()
        agents = json.loads(target.read_text(encoding="utf-8"))["agents"]
        assert {"system_prompt", "systemPrompt"}.isdisjoint(agents)
        assert "Wrote config:" in capsys.readouterr().out

    def test_init_config_refuses_to_overwrite_without_force(self, tmp_path, capsys):
        target = tmp_path / "config.json"
        target.write_text("{}", encoding="utf-8")

        exit_code = main(["--config", str(target), "--init-config"])

        assert exit_code == 1
        assert target.read_text(encoding="utf-8") == "{}"
        assert "Use --force" in capsys.readouterr().err

    def test_print_config_redacts_secrets(self, tmp_path, capsys):
        target = tmp_path / "config.json"
        target.write_text(
            json.dumps({
                "agents": {"systemPrompt": "old identity"},
                "providers": [{"name": "openai", "apiKey": "secret-key"}],
                "api": {"authToken": "secret-token"},
                "research": {"embeddingApiKey": "secret-embedding"},
            }),
            encoding="utf-8",
        )

        exit_code = main(["--config", str(target), "--print-config"])

        assert exit_code == 0
        output = capsys.readouterr().out
        data = json.loads(output)
        assert {"system_prompt", "systemPrompt"}.isdisjoint(data["agents"])
        assert data["providers"][0]["apiKey"] == "<redacted>"
        assert data["api"]["authToken"] == "<redacted>"
        assert data["research"]["embeddingApiKey"] == "<redacted>"
        assert "secret-key" not in output
