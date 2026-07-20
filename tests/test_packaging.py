"""Packaging and deployment tests for ggbot.

Verifies wheel contents, CLI entry point, and Docker build configuration.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest


class TestWheelContents:
    def test_wheel_includes_webui_static(self):
        """Wheel must contain the HTML SPA for the WebUI channel."""
        dist_dir = Path(__file__).parent.parent / "dist"
        wheels = list(dist_dir.glob("ggbot-*.whl"))
        if not wheels:
            pytest.skip("No wheel found — build it first with: python -m build --wheel")
        whl = wheels[0]
        with zipfile.ZipFile(whl) as zf:
            names = zf.namelist()
        static_files = [n for n in names if "webui/static/" in n]
        assert len(static_files) > 0, f"No webui/static files in {whl}"

    def test_wheel_includes_pyproject_toml(self):
        """Wheel should include pyproject.toml for PEP 621 metadata."""
        dist_dir = Path(__file__).parent.parent / "dist"
        wheels = list(dist_dir.glob("ggbot-*.whl"))
        if not wheels:
            pytest.skip("No wheel found")
        whl = wheels[0]
        with zipfile.ZipFile(whl) as zf:
            names = zf.namelist()
        # dist-info contains METADATA
        has_metadata = any(".dist-info/METADATA" in n for n in names)
        assert has_metadata, f"No .dist-info/METADATA in {whl}"


class TestCLIEntryPoint:
    def test_ggbot_command_available(self):
        """The 'ggbot' console script should be importable."""
        # Just check the module loads
        from ggbot.cli import main  # noqa: F401

    def test_ggbot_parser_no_args_targets_webui(self):
        """No args are valid because the console script starts the WebUI."""
        from ggbot.cli import build_parser

        args = build_parser().parse_args([])
        assert args.version is False
        assert args.host is None
        assert args.port is None

    def test_ggbot_version_exits_zero(self, capsys):
        """ggbot --version should print version and return 0."""
        from ggbot.cli import main

        exit_code = main(["--version"])
        assert exit_code == 0
        captured = capsys.readouterr()
        assert "0.1.0" in captured.out


class TestDockerfile:
    def test_dockerfile_exists(self):
        dockerfile = Path(__file__).parent.parent / "Dockerfile"
        assert dockerfile.exists(), "Dockerfile not found"

    def test_dockerfile_exposes_port(self):
        dockerfile = Path(__file__).parent.parent / "Dockerfile"
        content = dockerfile.read_text()
        assert "EXPOSE 8080" in content


class TestDeployFiles:
    def test_systemd_service_exists(self):
        svc = Path(__file__).parent.parent / "deploy" / "ggbot-gateway.service"
        assert svc.exists(), "systemd service file not found"

    def test_launchd_plist_exists(self):
        plist = Path(__file__).parent.parent / "deploy" / "com.ggbot.gateway.plist"
        assert plist.exists(), "launchd plist not found"
