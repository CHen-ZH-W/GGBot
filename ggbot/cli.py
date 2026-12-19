"""Command-line interface for ggbot.

The console script is intentionally WebUI-first::

    ggbot            – Start the local WebUI + API server
    ggbot --version  – Show version
"""

from __future__ import annotations

import argparse
import asyncio
import json
import signal
import sys
from pathlib import Path
from typing import Any

from ggbot import deepseek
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
from ggbot.providers.factory import create_providers_from_configs
from ggbot.research import register_research_runtime
from ggbot.session.manager import SessionManager
from ggbot.session.store import MemoryStore
from ggbot.tools.loader import build_mcp_client, load_builtin_tools
from ggbot.tools.registry import ToolRegistry


def _resolve_title_model(config: Any) -> str | None:
    provider = config.default_provider
    explicit = getattr(config.agents, "title_model", None)
    if explicit:
        return provider.model_id(str(explicit))
    if deepseek.official(provider.base_url):
        return deepseek.FLASH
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
    except ValueError as exc:
        print(
            f"ERROR: Invalid LLM provider configuration: {exc}",
            file=sys.stderr,
        )
        sys.exit(1)

    # Storage
    store = MemoryStore(config.workspace_path)

    session_manager = SessionManager(store)

    # Tools
    tool_registry = ToolRegistry(config.tools)
    tool_registry.register_many(load_builtin_tools(config.tools, research=config.research))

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
        "workspace": str(config.workspace_path),
        "allowed_hosts": getattr(config.api, "allowed_hosts", []),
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

    async def _run() -> None:
        loop = asyncio.get_running_loop()
        owner = asyncio.current_task()
        assert owner is not None
        stopping = False

        def _on_signal() -> None:
            # Wake the gateway owner, even during startup. Repeated signals
            # must not cancel checkpointing or the server's shutdown handshake.
            if not stopping and not owner.cancelling():
                owner.cancel()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, _on_signal)
            except NotImplementedError:
                # asyncio.run handles Ctrl+C on loops without POSIX signal support.
                pass

        try:
            await gateway.start()
            bind = http_config.get("host", "127.0.0.1")
            port = http_config.get("port", 8080)
            print(f"ggbot WebUI started: http://{bind}:{port}")
            print("Press Ctrl+C to stop.")

            await http_channel.wait_closed()
        except asyncio.CancelledError:
            if not owner.cancelling():
                raise
        finally:
            stopping = True
            print("\nShutting down...")
            http_channel.request_shutdown()
            await gateway.stop()

    asyncio.run(_run())
    print("GGBot stopped.")
    return 0


def cmd_version(_args: argparse.Namespace) -> int:
    """Show version."""
    print("ggbot 0.1.0")
    return 0


def cmd_init_config(args: argparse.Namespace, *, first_launch: bool = False) -> int:
    """Initialize once. An explicit reset requires --init-config --force."""
    target = Path(args.config).expanduser()
    try:
        written = write_default_config(target, overwrite=args.force)
    except FileExistsError:
        if first_launch and target.is_file():
            return 0
        print(
            f"Config already exists: {target}\n"
            "Use --force to overwrite it.",
            file=sys.stderr,
        )
        return 1
    except OSError as exc:
        print(f"Cannot create config at {target}: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote config: {written}")
    return 0


def cmd_print_config(args: argparse.Namespace) -> int:
    """Print the effective config with secrets redacted."""
    config = load_config(args.config)
    data = config.model_dump(by_alias=True, exclude_none=False)
    print(json.dumps(_redact_config(data), indent=2, ensure_ascii=False))
    return 0


def cmd_list_models(args: argparse.Namespace) -> int:
    """Show the same local catalog as the WebUI without starting the gateway."""
    provider = load_config(args.config).default_provider
    for i, entry in enumerate(provider.model_catalog()):
        details = " / ".join(entry.get("input_modalities", []))
        print(f"{entry['id']}{' (default)' if i == 0 else ''}  {details}".rstrip())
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
        description="GGBot: create the default research config on first launch and start the WebUI.",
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
        help="Create the DeepSeek and scientific retrieval config, then exit",
    )
    action_group.add_argument(
        "--list-models",
        action="store_true",
        help="List chat models for the configured provider and exit",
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
    if args.list_models:
        return cmd_list_models(args)

    target = Path(args.config).expanduser()
    if target == DEFAULT_CONFIG_PATH and not target.exists():
        if cmd_init_config(args, first_launch=True):
            return 1
    return cmd_webui(args)


if __name__ == "__main__":
    sys.exit(main())
