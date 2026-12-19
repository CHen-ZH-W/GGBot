"""HTTP channel fixtures and in-process ASGI clients."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from ggbot.bus.events import AgentMessage, InboundMessage, MessageRole, OutboundMessage
from ggbot.channels.base import GatewayProtocol
from ggbot.channels.http_channel import HTTPChannel
from ggbot.session.manager import SessionManager
from ggbot.session.store import MemoryStore


class MockAgentLoop:
    def __init__(self, workspace: Path) -> None:
        self.runs: list[tuple[InboundMessage, Any]] = []
        self._stream_cb: Any = None
        self.provider: Any = None
        self.session_manager = SessionManager(MemoryStore(workspace))

    def register_callbacks(self, *, on_stream: Any = None, **kwargs: Any) -> None:
        self._stream_cb = on_stream

    async def run_once(self, inbound: InboundMessage, reply: Any) -> None:
        self.runs.append((inbound, reply))
        session = self.session_manager.create_or_load(
            inbound.derive_session_key(),
            channel=inbound.channel,
        )
        assistant_text = "Hello from agent"
        self.session_manager.append_message(
            session,
            AgentMessage(role=MessageRole.USER, content=inbound.text),
            auto_save=False,
        )
        self.session_manager.append_message(
            session,
            AgentMessage(role=MessageRole.ASSISTANT, content=assistant_text),
            auto_save=False,
        )
        self.session_manager.save(session, fsync=False)
        await reply(OutboundMessage.from_inbound(inbound, assistant_text))


class MockGateway(GatewayProtocol):
    def __init__(self, workspace: Path) -> None:
        self.published: list[InboundMessage] = []
        self.agent_loop = MockAgentLoop(workspace)

        from ggbot.cron import CronManager
        self.cron_manager = CronManager(workspace=workspace)

    async def publish(self, inbound: InboundMessage) -> None:
        self.published.append(inbound)

    def is_authorized(self, channel: str, sender_id: str) -> bool:
        return True

    def request_pairing(
        self, channel: str, sender_id: str, metadata: dict[str, Any]
    ) -> None:
        pass


class BlockingAgentLoop:
    def __init__(self, workspace: Path) -> None:
        self.session_manager = SessionManager(MemoryStore(workspace))
        self.provider: Any = None
        self.started = asyncio.Event()
        self.cancelled = False
        self.stop_requests: list[str] = []

    def request_stop(self, session_key: str) -> None:
        self.stop_requests.append(session_key)

    async def run_once(self, inbound: InboundMessage, reply: Any) -> None:
        session = self.session_manager.create_or_load(
            inbound.derive_session_key(),
            channel=inbound.channel,
        )
        self.session_manager.append_message(
            session,
            AgentMessage(role=MessageRole.USER, content=inbound.text),
            auto_save=False,
        )
        self.session_manager.save(session, fsync=False)
        self.started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            self.cancelled = True
            raise


@pytest.fixture
def channel() -> HTTPChannel:
    ch = HTTPChannel(config={
        "allowed_hosts": ["testserver"],
        "host": "127.0.0.1",
        "port": 18080,
        "title_initial_delay_seconds": 0.0,
    })
    return ch


@pytest.fixture
def gateway(tmp_path: Path) -> MockGateway:
    return MockGateway(tmp_path)


@pytest.fixture
def client(channel: HTTPChannel, gateway: MockGateway) -> TestClient:
    """Create a TestClient for the HTTPChannel's FastAPI app."""
    # Bypass start() — just wire the gateway directly
    channel._gateway = gateway
    return TestClient(channel._app)


def asgi_request_json(channel: HTTPChannel, method: str, url: str, **kwargs: Any) -> tuple[int, dict[str, Any]]:
    async def _request() -> tuple[int, dict[str, Any]]:
        transport = httpx.ASGITransport(app=channel._app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.request(method, url, **kwargs)
            return resp.status_code, resp.json()

    return asyncio.run(_request())
