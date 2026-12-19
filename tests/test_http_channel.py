"""Gateway HTTP, WebSocket and channel behavior."""

from __future__ import annotations

import asyncio
import json
import signal
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from websockets import connect
from websockets.exceptions import ConnectionClosed

from ggbot.bus.events import InboundMessage, OutboundMessage
from ggbot.channels.http_channel import HTTPChannel
from tests.http_channel_fixtures import BlockingAgentLoop, MockGateway


async def test_shutdown_drains_http_and_closes_websocket_before_lifespan_exit(tmp_path, monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    channel = HTTPChannel({"host": "127.0.0.1", "port": 0})
    started = asyncio.Event()
    finish = asyncio.Event()
    events = []

    @asynccontextmanager
    async def lifespan(app):
        events.append("startup")
        yield
        events.append("shutdown")

    channel.app.router.lifespan_context = lifespan

    @channel.app.get("/pending")
    async def pending():
        started.set()
        await finish.wait()
        events.append("response")
        return {"finished": True}

    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    gateway = MockGateway(tmp_path)
    gateway.agent_loop = BlockingAgentLoop(tmp_path)
    await channel.start(gateway)
    server = channel._server
    task = channel._server_task
    try:
        async with asyncio.timeout(10):
            while not server.started:
                assert not task.done()
                await asyncio.sleep(0.01)
            assert all(signal.getsignal(sig) == handler for sig, handler in handlers.items())
            port = server.servers[0].sockets[0].getsockname()[1]
            async with (
                connect(f"ws://127.0.0.1:{port}/ws") as ws,
                httpx.AsyncClient(trust_env=False) as client,
            ):
                await ws.send(json.dumps({"type": "chat", "chat_id": "busy", "text": "hello"}))
                await gateway.agent_loop.started.wait()
                request = asyncio.create_task(client.get(f"http://127.0.0.1:{port}/pending"))
                await started.wait()
                waiter = asyncio.create_task(channel.wait_closed())
                await asyncio.sleep(0)
                waiter.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await waiter
                assert not task.cancelling()
                channel.request_shutdown()
                with pytest.raises(ConnectionClosed) as closed:
                    await ws.recv()
                assert closed.value.rcvd.code == 1012
                assert not task.done()
                finish.set()
                assert (await request).json() == {"finished": True}
                await channel.stop()
            assert events == ["startup", "response", "shutdown"]
            assert task.done() and not task.cancelled()
            assert gateway.agent_loop.cancelled
            assert not channel._websocket_tasks and not channel._active_runs
            assert not channel._manager._conns
            assert not server.servers[0].is_serving()
    finally:
        finish.set()
        await channel.stop()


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
    def test_websocket_chat(self, client: TestClient):
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "chat", "chat_id": "c1", "text": "hello"})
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

    def test_send_preserves_background_presentation_metadata(self, channel: HTTPChannel):
        delivered: list[dict[str, Any]] = []

        async def broadcast_json(payload: dict[str, Any]) -> None:
            delivered.append(payload)

        channel._manager.broadcast_json = broadcast_json  # type: ignore[method-assign]
        message = OutboundMessage(
            text="Original batch details",
            chat_id="batch-process",
            metadata={
                "background_event": "paper_batch_completed",
                "presentation": "collapsed_process_detail",
            },
        )

        asyncio.run(channel.send(message))

        assert delivered[0]["metadata"] == message.metadata

    def test_broadcast_uses_connection_snapshot(self, channel: HTTPChannel):
        sent: list[str] = []

        class MutatingSocket:
            def __init__(self, name: str) -> None:
                self.name = name
                self.peer: MutatingSocket | None = None

            async def send_json(self, data: dict[str, Any]) -> None:
                sent.append(self.name)
                if self.peer is not None:
                    channel._manager.disconnect(self.peer)  # type: ignore[arg-type]

        first = MutatingSocket("first")
        second = MutatingSocket("second")
        first.peer = second
        second.peer = first
        channel._manager._conns.update({first, second})  # type: ignore[arg-type]

        asyncio.run(channel._manager.broadcast_json({"type": "title"}))

        assert sorted(sent) == ["first", "second"]

    def test_stalled_socket_does_not_block_healthy_broadcast(
        self,
        channel: HTTPChannel,
    ):
        delivered: list[dict[str, Any]] = []
        never = asyncio.Event()

        class StalledSocket:
            closed = False

            async def send_json(self, data: dict[str, Any]) -> None:
                await never.wait()

            async def close(self, code: int = 1000) -> None:
                self.closed = True

        class HealthySocket:
            async def send_json(self, data: dict[str, Any]) -> None:
                delivered.append(data)

        async def run() -> None:
            channel._manager._send_timeout_seconds = 0.01
            stalled = StalledSocket()
            healthy = HealthySocket()
            channel._manager._conns.update({stalled, healthy})  # type: ignore[arg-type]

            await asyncio.wait_for(
                channel._manager.broadcast_json({"type": "delta", "text": "still live"}),
                timeout=0.1,
            )

            assert delivered == [{"type": "delta", "text": "still live"}]
            assert stalled not in channel._manager._conns
            assert healthy in channel._manager._conns
            assert stalled.closed is True

        asyncio.run(run())

    def test_final_webui_reply_reaches_replacement_socket(
        self,
        channel: HTTPChannel,
    ):
        delivered: list[dict[str, Any]] = []

        class Socket:
            async def send_json(self, data: dict[str, Any]) -> None:
                delivered.append(data)

        async def run() -> None:
            original = Socket()
            replacement = Socket()
            channel._manager._conns.add(replacement)  # type: ignore[arg-type]
            reply = channel._make_ws_reply(original, "reconnected")
            inbound = InboundMessage(
                text="question",
                channel="webui",
                chat_id="reconnected",
            )

            await reply(OutboundMessage.from_inbound(inbound, "final answer"))

        asyncio.run(run())

        assert delivered == [{
            "type": "message",
            "chat_id": "reconnected",
            "text": "final answer",
            "message_type": "text",
            "done": True,
        }]
