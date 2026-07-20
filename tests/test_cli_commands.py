"""Tests for ggbot CLI argument parsing (unit level, no network)."""

from __future__ import annotations

import json

from ggbot.cli import build_parser, main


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
    def test_init_config_writes_file(self, tmp_path, capsys):
        target = tmp_path / "config.json"

        exit_code = main(["--config", str(target), "--init-config"])

        assert exit_code == 0
        assert target.exists()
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
        assert data["providers"][0]["apiKey"] == "<redacted>"
        assert data["api"]["authToken"] == "<redacted>"
        assert data["research"]["embeddingApiKey"] == "<redacted>"
        assert "secret-key" not in output
