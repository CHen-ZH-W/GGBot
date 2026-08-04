"""Command-line interface for ggbot.

The console script is intentionally WebUI-first::

    ggbot            – Start the local WebUI + API server
    ggbot --version  – Show version
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import signal
import sys
from pathlib import Path
from typing import Any

from ggbot.agent.context import ContextBuilder
from ggbot.agent.loop import AgentLoop
from ggbot.bus.queue import MessageBus
from ggbot.config import (
    DEFAULT_CONFIG_PATH,
    load_config,
    write_default_config,
)
from ggbot.gateway import Gateway
from ggbot.memory.consolidator import Consolidator
from ggbot.research import register_research_runtime
from ggbot.providers.factory import create_providers_from_configs
from ggbot.session.manager import SessionManager
from ggbot.session.store import MemoryStore
from ggbot.skills.loader import SkillLoader
from ggbot.skills.create_tool import SkillCreateTool
from ggbot.skills.tool import SkillLoadTool
from ggbot.tools.loader import build_mcp_client, load_builtin_tools
from ggbot.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


def _resolve_title_model(config: Any) -> str | None:
    explicit = getattr(config.agents, "title_model", None)
    if explicit:
        return str(explicit)
    default_model = str(getattr(config.default_provider, "model", "") or "")
    if default_model.casefold() == "deepseek-reasoner":
        return "deepseek-chat"
    return None


# ---------------------------------------------------------------------------
# Shared pipeline builder
# ---------------------------------------------------------------------------


def _build_gateway(config_path: str | None = None):
    """Build and return (gateway, config) ready for channels to be attached."""
    from ggbot.config import GGBotConfig

    config: GGBotConfig = load_config(config_path)

    # Provider
    try:
        provider = create_providers_from_configs(config.providers)
    except ValueError:
        print(
            "ERROR: No LLM provider configured. Add a provider in ~/.ggbot/config.json.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Storage
    store = MemoryStore(config.workspace_path)

    # Skills (loaded before SessionManager so default metadata can be set)
    skills_dir = config.workspace_path.parent / "skills"
    skill_loader = SkillLoader(skills_dir)
    skill_loader.scan()
    skills_summary = skill_loader.summary
    if skills_summary:
        logger.info("Loaded %d skill(s)", len(skill_loader.list_skills()))
    else:
        skills_summary = ""

    session_manager = SessionManager(store, default_metadata={"skills_summary": skills_summary})

    # Tools
    tool_registry = ToolRegistry(config.tools)
    tool_registry.register_many(load_builtin_tools())
    # Always register skill tools so agents can create/load skills
    tool_registry.register(SkillCreateTool(skill_loader, skills_dir))
    tool_registry.register(SkillLoadTool(skill_loader, read_only=True))

    # Context + consolidator
    context_builder = ContextBuilder(config)
    consolidator = Consolidator(
        provider=provider,
        store=store,
        context_budget=getattr(config.gateway, "effective_context_budget", 65536),
        keep_recent_tokens=getattr(config.gateway, "keep_recent_tokens", 20000),
        buffer_ratio=getattr(config.gateway, "buffer_ratio", 0.85),
    )

    # AgentLoop
    agent_loop = AgentLoop(
        config=config,
        session_manager=session_manager,
        context_builder=context_builder,
        provider=provider,
        tool_registry=tool_registry,
        consolidator=consolidator,
    )

    # MCP client (built from config.tools.mcpServers)
    mcp_client = build_mcp_client(config)

    # Message bus + gateway
    message_bus = MessageBus()
    gateway = Gateway(
        agent_loop=agent_loop,
        message_bus=message_bus,
        delta_debounce_ms=getattr(config.gateway, "delta_debounce_ms", 100.0),
        mcp_client=mcp_client,
    )

    # Mount research runtime (profile injection, storage, API routes)
    if getattr(config, "research", None) and config.research.enabled:
        register_research_runtime(gateway, config)

    return gateway, config


# ---------------------------------------------------------------------------
# Command: WebUI
# ---------------------------------------------------------------------------


def cmd_webui(args: argparse.Namespace) -> int:
    """Start the local WebUI + API server."""
    gateway, config = _build_gateway(args.config)

    # HTTP channel
    from ggbot.channels.http_channel import HTTPChannel

    http_config = {
        "host": args.host or getattr(config.api, "host", "127.0.0.1"),
        "port": int(args.port or getattr(config.api, "port", 8080)),
        "websocket_send_timeout_seconds": getattr(
            config.channels,
            "websocket_send_timeout_seconds",
            1.0,
        ),
        "title_model": _resolve_title_model(config),
        "title_max_tokens": getattr(config.agents, "title_max_tokens", None),
        "title_initial_delay_seconds": getattr(
            config.agents,
            "title_initial_delay_seconds",
            0.0,
        ),
        "title_timeout_seconds": getattr(config.agents, "title_timeout_seconds", None),
        "title_retry_timeout_seconds": getattr(
            config.agents,
            "title_retry_timeout_seconds",
            None,
        ),
        "title_empty_retry_seconds": getattr(config.agents, "title_empty_retry_seconds", 300.0),
    }
    auth_token = args.token or getattr(config.api, "auth_token", None)
    if auth_token:
        http_config["auth_token"] = auth_token

    http_channel = HTTPChannel(config=http_config)
    gateway.register_channel(http_channel)

    if getattr(config, "research", None) and config.research.enabled:
        from ggbot.research.api import register_routes

        register_routes(gateway)

    # Register progress callback for WebUI tool execution feedback
    async def _on_progress(text: str, session_key: str = "") -> None:
        # Extract chat_id from session_key (format: "webui:<chat_id>")
        chat_id = session_key.split(":", 1)[1] if ":" in session_key else "webui"
        await http_channel.send_progress(chat_id, text)

    gateway.agent_loop.register_callbacks(on_progress=_on_progress)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    async def _signal_handler() -> None:
        # Wait for a signal, then trigger shutdown
        try:
            while True:
                await asyncio.sleep(1)
        except asyncio.CancelledError:
            pass

    def _on_signal(signum: int, frame: object) -> None:
        logger.info("Received signal %d, shutting down...", signum)
        # Cancel the waiter so _run can proceed to stop
        for task in asyncio.all_tasks(loop):
            if task is not main_task:
                task.cancel()

    # Register signal handlers on the running loop
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _on_signal, sig, None)
        except NotImplementedError:
            # Windows doesn't support add_signal_handler
            pass

    async def _run() -> None:
        await gateway.start()
        bind = http_config.get("host", "127.0.0.1")
        port = http_config.get("port", 8080)
        print(f"ggbot WebUI started: http://{bind}:{port}")
        print("Press Ctrl+C to stop.")

        # Block until cancelled by signal
        try:
            while True:
                await asyncio.sleep(1)
        except asyncio.CancelledError:
            pass
        finally:
            print("\nShutting down...")
            await gateway.stop()

    try:
        main_task = loop.create_task(_run())
        loop.run_until_complete(main_task)
    except KeyboardInterrupt:
        pass
    finally:
        # Cancel remaining tasks
        pending = asyncio.all_tasks(loop)
        for task in pending:
            task.cancel()
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        loop.close()

    return 0


def cmd_version(_args: argparse.Namespace) -> int:
    """Show version."""
    print("ggbot 0.1.0")
    return 0


def cmd_init_config(args: argparse.Namespace) -> int:
    """Create a starter config file."""
    target = Path(args.config).expanduser()
    if target.exists() and not args.force:
        print(
            f"Config already exists: {target}\n"
            "Use --force to overwrite it.",
            file=sys.stderr,
        )
        return 1
    written = write_default_config(target)
    print(f"Wrote config: {written}")
    return 0


def cmd_print_config(args: argparse.Namespace) -> int:
    """Print the effective config with secrets redacted."""
    config = load_config(args.config)
    data = config.model_dump(by_alias=True, exclude_none=False)
    print(json.dumps(_redact_config(data), indent=2, ensure_ascii=False))
    return 0


def _redact_config(value):
    if isinstance(value, dict):
        redacted = {}
        for key, item in value.items():
            if key in {"apiKey", "embeddingApiKey", "authToken"} and item:
                redacted[key] = "<redacted>"
            else:
                redacted[key] = _redact_config(item)
        return redacted
    if isinstance(value, list):
        return [_redact_config(item) for item in value]
    return value


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ggbot",
        description="ggbot: local WebUI for research-oriented personal AI workflows",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help=f"Path to config file (default: {DEFAULT_CONFIG_PATH})",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="WebUI bind address (default: api.host from config, then 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="WebUI bind port (default: api.port from config, then 8080)",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Bearer token for WebUI/API requests (optional)",
    )
    action_group = parser.add_mutually_exclusive_group()
    action_group.add_argument(
        "--version",
        action="store_true",
        help="Show version and exit",
    )
    action_group.add_argument(
        "--init-config",
        action="store_true",
        help="Write a starter config file to --config path and exit",
    )
    action_group.add_argument(
        "--print-config",
        action="store_true",
        help="Print the effective config with secrets redacted and exit",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing config when used with --init-config",
    )

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.force and not args.init_config:
        parser.error("--force can only be used with --init-config")
    if args.version:
        return cmd_version(args)
    if args.init_config:
        return cmd_init_config(args)
    if args.print_config:
        return cmd_print_config(args)

    return cmd_webui(args)


if __name__ == "__main__":
    sys.exit(main())
