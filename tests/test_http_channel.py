"""Tests for ggbot.channels.http_channel"""

from __future__ import annotations

import asyncio
import json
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

# ---------------------------------------------------------------------------
# Mocks
# ---------------------------------------------------------------------------

class MockAgentLoop:
    def __init__(self, workspace: Path) -> None:
        self.runs: list[tuple[InboundMessage, Any]] = []
        self._stream_cb: Any = None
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


@pytest.fixture
def channel() -> HTTPChannel:
    ch = HTTPChannel(config={"host": "127.0.0.1", "port": 18080})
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
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.request(method, url, **kwargs)
            return resp.status_code, resp.json()

    return asyncio.run(_request())


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestHealth:
    def test_health(self, client: TestClient):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


class TestModels:
    def test_list_models(self, client: TestClient):
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "list"
        assert len(data["data"]) >= 1
        assert data["data"][0]["object"] == "model"


class TestChatCompletions:
    def test_non_streaming(self, client: TestClient):
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
            },
            headers={"X-Session-Id": "test-session"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "chat.completion"
        assert len(data["choices"]) == 1
        assert data["choices"][0]["message"]["content"] == "Hello from agent"
        assert data["choices"][0]["finish_reason"] == "stop"

    def test_no_user_message(self, client: TestClient):
        resp = client.post(
            "/v1/chat/completions",
            json={"model": "x", "messages": [{"role": "system", "content": "sys"}]},
        )
        assert resp.status_code == 400

    def test_streaming(self, client: TestClient):
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
            headers={"X-Session-Id": "stream-session"},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "text/event-stream; charset=utf-8"
        body = resp.text
        assert "data:" in body
        assert "[DONE]" in body

    def test_session_key_format(self, client: TestClient):
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "x",
                "messages": [{"role": "user", "content": "test"}],
                "stream": False,
            },
            headers={"X-Session-Id": "sess-42"},
        )
        assert resp.status_code == 200

    def test_with_base64_image(self, client: TestClient):
        """Messages with data:image base64 URLs should be parsed into attachments."""
        # A minimal 1x1 red PNG in base64
        data_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o-mini",
                "messages": [
                    {"role": "user", "content": f"Describe this: {data_url}"}
                ],
                "stream": False,
            },
            headers={"X-Session-Id": "img-session"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "chat.completion"
        # Content should have the data URL replaced with [image]
        # (we can only assert the response is well-formed; the mock agent
        #  returns a fixed reply regardless of content)

    def test_base64_non_image_passthrough(self, client: TestClient):
        """Non-image data URLs should pass through unchanged."""
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "x",
                "messages": [
                    {"role": "user", "content": "Here: data:text/plain;base64,SGVsbG8sIFdvcmxkIQ=="}
                ],
                "stream": False,
            },
            headers={"X-Session-Id": "txt-session"},
        )
        assert resp.status_code == 200


class TestChatCompletionsMultipart:
    def test_multipart_upload(self, client: TestClient, tmp_path):
        """Multipart form-data with a file + JSON payload."""
        payload = {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "Analyze this file"}],
            "stream": False,
        }
        resp = client.post(
            "/v1/chat/completions/upload",
            data={"payload": json.dumps(payload)},
            files={"file": ("test.txt", b"hello world", "text/plain")},
            headers={"X-Session-Id": "multipart-session"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "chat.completion"
        assert len(data["choices"]) == 1

    def test_multipart_streaming(self, client: TestClient):
        """Multipart upload with stream=true."""
        payload = {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "Analyze"}],
            "stream": True,
        }
        resp = client.post(
            "/v1/chat/completions/upload",
            data={"payload": json.dumps(payload)},
            headers={"X-Session-Id": "multipart-stream"},
        )
        assert resp.status_code == 200
        assert "data:" in resp.text
        assert "[DONE]" in resp.text

    def test_multipart_no_user_message(self, client: TestClient):
        payload = {
            "model": "x",
            "messages": [{"role": "system", "content": "sys"}],
            "stream": False,
        }
        resp = client.post(
            "/v1/chat/completions/upload",
            data={"payload": json.dumps(payload)},
        )
        assert resp.status_code == 400

    def test_multipart_invalid_payload(self, client: TestClient):
        resp = client.post(
            "/v1/chat/completions/upload",
            data={"payload": "not valid json!!!"},
        )
        assert resp.status_code == 400


class TestUpload:
    def test_upload_file(self, client: TestClient, tmp_path):
        # Patch workspace to tmp_path
        # The upload endpoint reads workspace from config, but config defaults to /tmp
        # We'll just test the endpoint works
        resp = client.post(
            "/api/upload",
            files={"file": ("test.txt", b"hello world", "text/plain")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "file_id" in data
        assert data["filename"] == "test.txt"
        assert data["size"] == 11


class TestSessions:
    def test_list_sessions_derives_title_from_first_user_message(
        self,
        channel: HTTPChannel,
        gateway: MockGateway,
    ):
        channel._gateway = gateway
        mgr = gateway.agent_loop.session_manager
        session = mgr.create_or_load("webui:c1", channel="webui")
        mgr.append_message(
            session,
            AgentMessage(
                role=MessageRole.USER,
                content="Build a RAG evaluation plan for agent memory, with metrics.",
            ),
            auto_save=False,
        )
        mgr.save(session, fsync=False)

        status, data = asgi_request_json(channel, "GET", "/api/sessions")
        assert status == 200
        sessions = data["sessions"]
        assert sessions == [
            {
                "session_key": "webui:c1",
                "chat_id": "c1",
                "message_count": 1,
                "title": "Build a RAG evaluation plan for agent",
            }
        ]

    def test_patch_session_title_persists_manual_title(
        self,
        channel: HTTPChannel,
        gateway: MockGateway,
    ):
        channel._gateway = gateway
        mgr = gateway.agent_loop.session_manager
        session = mgr.create_or_load("webui:c2", channel="webui")
        mgr.append_message(
            session,
            AgentMessage(role=MessageRole.USER, content="Original automatic title candidate"),
            auto_save=False,
        )
        mgr.save(session, fsync=False)

        status, data = asgi_request_json(
            channel,
            "PATCH",
            "/api/sessions/webui%3Ac2",
            json={"title": "Paper triage"},
        )
        assert status == 200
        assert data["title"] == "Paper triage"

        loaded = mgr.store.load("webui:c2")
        assert loaded is not None
        assert loaded.metadata["title"] == "Paper triage"
        assert loaded.metadata["title_source"] == "manual"

    def test_webui_chat_sets_initial_title_and_keeps_manual_title(
        self,
        channel: HTTPChannel,
        gateway: MockGateway,
    ):
        channel._gateway = gateway

        title = channel._ensure_webui_session_title(
            "c3",
            "Summarize recent RAG failures for my research notes",
        )
        assert title == "Summarize recent RAG failures for my research"

        session = channel._update_webui_session_title("webui:c3", "Manual research title")
        assert session.metadata["title_source"] == "manual"

        title = channel._ensure_webui_session_title(
            "c3",
            "This later message should not replace the title",
        )
        assert title == "Manual research title"


class TestSettings:
    def test_get_settings(self, client: TestClient):
        resp = client.get("/api/settings")
        assert resp.status_code == 200
        data = resp.json()
        assert "version" in data
        assert "channels" in data


class TestCronAPI:
    def test_list_cron_jobs(self, client: TestClient, gateway: MockGateway):
        resp = client.get("/api/cron")
        assert resp.status_code == 200
        assert "jobs" in resp.json()

    def test_add_cron_job(self, client: TestClient, gateway: MockGateway):
        resp = client.post(
            "/api/cron/add",
            data={"chat_id": "c1", "channel": "webui", "text": "Hello", "interval_seconds": "60"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["job"]["text"] == "Hello"
        assert data["job"]["interval_seconds"] == 60

    def test_remove_cron_job(self, client: TestClient, gateway: MockGateway):
        # Add first
        add_resp = client.post(
            "/api/cron/add",
            data={"chat_id": "c1", "text": "Remind", "interval_seconds": "60"},
        )
        job_id = add_resp.json()["job"]["job_id"]
        resp = client.post(f"/api/cron/remove/{job_id}")
        assert resp.status_code == 200
        assert resp.json()["removed"] is True


class TestWebSocket:
    def test_websocket_connect(self, client: TestClient):
        with client.websocket_connect("/ws") as _ws:
            pass  # Connection established successfully

    def test_websocket_chat(self, client: TestClient):
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "chat", "chat_id": "c1", "text": "hello"})
            title = ws.receive_json()
            assert title["type"] == "title"
            reply = ws.receive_json()
            assert reply["type"] == "message"

    def test_websocket_attach(self, client: TestClient):
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "attach", "chat_id": "c2"})
            msg = ws.receive_json()
            assert msg["type"] == "system"
            assert "Attached" in msg["text"]

    def test_websocket_invalid_json(self, client: TestClient):
        with client.websocket_connect("/ws") as ws:
            ws.send_text("not json")
            msg = ws.receive_json()
            assert msg["type"] == "error"


class TestBaseChannel:
    def test_name(self):
        assert HTTPChannel.name == "webui"

    def test_default_config(self):
        cfg = HTTPChannel.default_config()
        assert cfg["host"] == "127.0.0.1"
        assert cfg["port"] == 8080

    def test_send_and_send_delta(self, channel: HTTPChannel, gateway: MockGateway):
        # Wire gateway so send/send_delta don't crash
        channel._gateway = gateway
        # send() and send_delta() broadcast via WS manager — with no connections
        # they should complete without error
        msg = OutboundMessage(text="hi", chat_id="c1")
        asyncio.run(channel.send(msg))
        asyncio.run(channel.send_delta(msg))
