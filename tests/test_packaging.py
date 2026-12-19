"""Packaging and deployment tests for ggbot.

Verifies wheel contents, CLI entry point, and Docker build configuration.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from configparser import ConfigParser
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def wheel(tmp_path_factory):
    """Build the current package once, keeping all generated files outside the checkout."""
    work = tmp_path_factory.mktemp("packaging")
    source = work / "source"
    shutil.copytree(
        ROOT / "ggbot", source / "ggbot",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )
    for name in ("pyproject.toml", "MANIFEST.in", "LICENSE"):
        shutil.copy2(ROOT / name, source / name)
    subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(work)],
        cwd=source, check=True,
    )
    (path,) = work.glob("ggbot-*.whl")
    with zipfile.ZipFile(path) as archive:
        yield archive


class TestWheelContents:
    def test_packaged_sources_and_webui_match_checkout(self, wheel):
        static = ROOT / "ggbot/channels/webui/static"
        files = [*(ROOT / "ggbot").rglob("*.py"), *static.rglob("*")]
        expected = {p.relative_to(ROOT).as_posix() for p in files if p.is_file()}
        assert "ggbot/channels/webui/static/ui.js" in expected
        packaged = {name for name in wheel.namelist() if name.startswith("ggbot/")}
        assert packaged == expected
        assert not any(name.startswith("ggbot/skills/") for name in packaged)
        for name in expected:
            assert wheel.read(name) == (ROOT / name).read_bytes(), name

    def test_wheel_metadata_and_console_script(self, wheel):
        (metadata,) = [n for n in wheel.namelist() if n.endswith(".dist-info/METADATA")]
        assert b"Name: ggbot" in wheel.read(metadata).splitlines()
        scripts = ConfigParser()
        scripts.read_string(wheel.read(metadata.removesuffix("METADATA") + "entry_points.txt").decode())
        assert scripts["console_scripts"]["ggbot"] == "ggbot.cli:main"


class TestCLIEntryPoint:
    def test_ggbot_command_available(self):
        """The 'ggbot' console script should be importable."""
        # Just check the module loads
        from ggbot.cli import main
        assert callable(main)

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
        dockerfile = ROOT / "Dockerfile"
        assert dockerfile.exists(), "Dockerfile not found"

    def test_dockerfile_exposes_port(self):
        dockerfile = ROOT / "Dockerfile"
        content = dockerfile.read_text()
        assert "EXPOSE 8080" in content


class TestDeployFiles:
    def test_systemd_service_exists(self):
        svc = ROOT / "deploy" / "ggbot-gateway@.service"
        assert svc.exists(), "systemd service file not found"

    def test_launchd_plist_exists(self):
        plist = ROOT / "deploy" / "com.ggbot.gateway.plist"
        assert plist.exists(), "launchd plist not found"
