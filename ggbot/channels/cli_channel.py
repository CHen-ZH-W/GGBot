"""CLI Channel — reads from stdin, writes to stdout.

Implements ``BaseChannel``.  Supports both interactive REPL mode and
single-shot mode.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from typing import Any

from ggbot.bus.events import OutboundMessage, OutboundMessageType
from ggbot.channels.base import BaseChannel, GatewayProtocol

logger = logging.getLogger(__name__)


class CLIChannel(BaseChannel):
    """Command-line interface channel."""

    name = "cli"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        self._session_counter = 0
        self._running = False
        self._repl_task: asyncio.Task[None] | None = None

    # ------------------------------------------------------------------
    # BaseChannel overrides
    # ------------------------------------------------------------------

    async def start(self, gateway: GatewayProtocol) -> None:
        await super().start(gateway)
        self._running = True
        logger.info("CLIChannel started")

    async def stop(self) -> None:
        self._running = False
        if self._repl_task is not None and not self._repl_task.done():
            self._repl_task.cancel()
            try:
                await self._repl_task
            except asyncio.CancelledError:
                pass
        logger.info("CLIChannel stopped")

    async def send(self, message: OutboundMessage) -> None:
        """Print a complete outbound message to stdout."""
        prefix = ""
        if message.message_type == OutboundMessageType.ERROR:
            prefix = "[ERROR] "
        elif message.message_type == OutboundMessageType.SYSTEM:
            prefix = "[SYSTEM] "
        elif message.message_type == OutboundMessageType.TOOL_RESULT:
            prefix = "[TOOL] "

        print(f"{prefix}{message.text}")
        sys.stdout.flush()

    async def send_delta(self, message: OutboundMessage) -> None:
        """Print a stream delta without a trailing newline."""
        print(message.text, end="", flush=True)

    # ------------------------------------------------------------------
    # Modes
    # ------------------------------------------------------------------

    async def run_single(self, text: str, *, chat_id: str | None = None) -> None:
        """Process a single message and exit."""
        self._session_counter += 1
        if chat_id is None:
            chat_id = f"shot-{self._session_counter}"

        self._handle_message(
            sender_id="cli_user",
            chat_id=chat_id,
            content=text,
        )
        # Give the async pipeline a moment to finish
        await asyncio.sleep(0.1)

    async def run_interactive(self) -> None:
        """Run the interactive REPL."""
        self._session_counter += 1
        chat_id = f"repl-{self._session_counter}"
        current_chat_id = chat_id

        print(f"ggbot v0.1.0 — session: cli:{current_chat_id}")
        print("Type /stop to cancel, /new for a new session, /quit to exit.\n")

        loop = asyncio.get_event_loop()

        while self._running:
            try:
                # Run blocking input() in executor
                raw = await loop.run_in_executor(None, sys.stdin.readline)
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye.")
                break

            stripped = raw.strip()
            if not stripped:
                continue
            if stripped in ("/quit", "/exit"):
                print("Goodbye.")
                break

            # Handle /new inline for UX convenience
            if stripped.startswith("/new"):
                self._session_counter += 1
                current_chat_id = f"repl-{self._session_counter}"
                print(f"[SYSTEM] New session: cli:{current_chat_id}")
                continue

            self._handle_message(
                sender_id="cli_user",
                chat_id=current_chat_id,
                content=stripped,
            )

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------

    @classmethod
    def default_config(cls) -> dict[str, Any]:
        return {"color": True}
