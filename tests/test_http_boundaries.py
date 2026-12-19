"""Offline HTTP and raw-ASGI WebSocket boundary regression tests."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx

from ggbot.bus.events import OutboundMessage
from ggbot.channels.http_channel import HTTPChannel
from ggbot.research.api import register_routes


class Socket:
    def __init__(self, channel, *, origin='http://testserver', cookie=''):
        self.channel = channel
        self.incoming = asyncio.Queue()
        self.outgoing = asyncio.Queue()
        self.scope = {
            'type': 'websocket', 'asgi': {'version': '3.0'}, 'scheme': 'ws',
            'path': '/ws', 'raw_path': b'/ws', 'query_string': b'',
            'root_path': '', 'headers': [(b'host', b'testserver'), (b'origin', origin.encode()), (b'cookie', cookie.encode())],
            'client': ('127.0.0.1', 1234), 'server': ('testserver', 80), 'subprotocols': [],
        }

    async def connect(self):
        await self.incoming.put({'type': 'websocket.connect'})
        self.task = asyncio.create_task(self.channel.app(self.scope, self.incoming.get, self.outgoing.put))
        return await asyncio.wait_for(self.outgoing.get(), 2)

    async def send(self, data):
        await self.incoming.put({'type': 'websocket.receive', 'text': json.dumps(data)})

    async def message(self):
        event = await asyncio.wait_for(self.outgoing.get(), 2)
        return json.loads(event['text'])

    async def close(self):
        if not self.task.done():
            await self.incoming.put({'type': 'websocket.disconnect', 'code': 1000})
        await asyncio.wait_for(self.task, 2)


def test_auth_covers_extension_routes_browser_cookie_and_origin():
    async def run():
        channel = HTTPChannel({'allowed_hosts': ['testserver'], 'auth_token': 'secret'})
        register_routes(SimpleNamespace(channels={'webui': channel}))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=channel.app), base_url='http://testserver') as client:
            for path in ['/api/settings', '/api/research/background-runs', '/docs', '/openapi.json']:
                assert (await client.get(path)).status_code == 401
            assert (await client.get('/health')).status_code == 200
            assert (await client.get('/api/research/background-runs', headers={'Authorization': 'Bearer secret'})).status_code == 200
            assert (await client.post('/api/auth/login', json={'token': 'secret'}, headers={'Origin': 'https://evil.test'})).status_code == 403
            assert (await client.post('/api/auth/login', json={'token': 'wrong'})).status_code == 401
            response = await client.post('/api/auth/login', json={'token': 'secret'}, headers={'Origin': 'http://testserver'})
            assert response.status_code == 200
            assert 'HttpOnly' in response.headers['set-cookie']
            assert 'SameSite=strict' in response.headers['set-cookie']
            assert (await client.get('/api/research/background-runs')).status_code == 200
            assert (await client.post('/api/cron/add', headers={'Origin': 'http://evil.test'})).status_code == 403
            cookie = 'ggbot_session=' + client.cookies['ggbot_session']
            socket = Socket(channel, cookie=cookie)
            assert (await socket.connect())['type'] == 'websocket.accept'
            await socket.send({'type': 'attach', 'chat_id': 'one'})
            assert (await socket.message())['type'] == 'system'
            bad = Socket(channel, cookie=cookie, origin='http://evil.test')
            assert (await bad.connect())['type'] == 'websocket.close'
            await bad.close()
            assert (await client.post('/api/auth/logout')).status_code == 200
            assert (await client.get('/api/research/background-runs')).status_code == 401
            await socket.close()
        await channel.stop()
    asyncio.run(run())


def test_websocket_long_run_does_not_block_stop_or_other_chat(tmp_path: Path):
    async def run():
        channel = HTTPChannel({'allowed_hosts': ['testserver'], 'workspace': str(tmp_path)})
        entered = asyncio.Event()
        release = asyncio.Event()
        seen = []
        async def run_once(inbound, reply):
            seen.append((inbound.chat_id, inbound.text))
            if inbound.text == 'slow':
                entered.set()
                await release.wait()
            elif inbound.text == '/stop':
                release.set()
            await reply(OutboundMessage.from_inbound(inbound, inbound.text))
        channel._gateway = SimpleNamespace(agent_loop=SimpleNamespace(run_once=run_once))
        socket = Socket(channel)
        assert (await socket.connect())['type'] == 'websocket.accept'
        await socket.send({'type': 'chat', 'chat_id': 'one', 'text': 'slow'})
        await asyncio.wait_for(entered.wait(), 2)
        await socket.send({'type': 'chat', 'chat_id': 'two', 'text': 'other'})
        assert (await socket.message())['chat_id'] == 'two'
        await socket.send({'type': 'chat', 'chat_id': 'one', 'text': '/stop'})
        await asyncio.wait_for(release.wait(), 2)
        assert ('one', '/stop') in seen
        await socket.close()
        await channel.stop()
    asyncio.run(run())


def test_upload_is_bounded_and_attached_to_websocket_message(tmp_path: Path):
    async def run():
        channel = HTTPChannel({'allowed_hosts': ['testserver'], 'workspace': str(tmp_path), 'max_upload_bytes': 8})
        received = asyncio.Future()
        async def run_once(inbound, reply):
            if not received.done():
                received.set_result(inbound)
        channel._gateway = SimpleNamespace(agent_loop=SimpleNamespace(run_once=run_once))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=channel.app), base_url='http://testserver') as client:
            assert (await client.post('/api/upload', files={'file': ('large.md', b'123456789')})).status_code == 413
            assert not list((tmp_path / 'uploads').iterdir())
            response = await client.post('/api/upload', files={'file': ('../../sample.md', b'hello')})
            assert response.status_code == 200
            file_id = response.json()['file_id']
            socket = Socket(channel)
            assert (await socket.connect())['type'] == 'websocket.accept'
            await socket.send({'type': 'chat', 'chat_id': 'one', 'text': 'read this', 'file_ids': [file_id]})
            inbound = await asyncio.wait_for(received, 2)
            attachment = inbound.metadata['attachments'][0]
            path = Path(attachment['url'])
            assert path.parent == tmp_path / 'uploads'
            assert path.suffix == '.md' and path.read_text() == 'hello'
            assert attachment['filename'] == 'sample.md'
            await socket.send({'type': 'chat', 'chat_id': 'two', 'text': 'read this', 'file_ids': ['unknown']})
            assert (await socket.message())['type'] == 'error'
            await socket.close()
        await channel.stop()
    asyncio.run(run())


def test_request_limit_also_rejects_chunked_body():
    async def run():
        channel = HTTPChannel({'allowed_hosts': ['testserver'], 'max_request_bytes': 16})
        async def chunks():
            yield b'a' * 10
            yield b'b' * 10
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=channel.app), base_url='http://testserver') as client:
            assert (await client.post('/api/auth/login', content=chunks())).status_code == 413
    asyncio.run(run())


def test_rebinding_host_and_expired_websocket_cookie_are_rejected():
    async def run():
        channel = HTTPChannel({'auth_token': 'secret', 'allowed_hosts': ['testserver']})
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=channel.app), base_url='http://testserver') as client:
            response = await client.get('/health', headers={'Host': 'hostile.example', 'Origin': 'http://hostile.example'})
            assert response.status_code == 400
            await client.post('/api/auth/login', json={'token': 'secret'})
            session_id = client.cookies['ggbot_session']
            socket = Socket(channel, cookie='ggbot_session=' + session_id)
            assert (await socket.connect())['type'] == 'websocket.accept'
            channel._browser_sessions[session_id] = 0
            await channel._manager.broadcast_json({'type': 'message', 'text': 'private'})
            event = await asyncio.wait_for(socket.outgoing.get(), 2)
            assert event['type'] == 'websocket.close' and event['code'] == 1008
            assert socket not in channel._manager._conns
            await socket.close()
        await channel.stop()
    asyncio.run(run())


def test_upload_collision_preserves_existing_file(tmp_path: Path):
    from io import BytesIO
    from fastapi import UploadFile
    from ggbot.channels.uploads import save_upload
    destination = tmp_path / 'existing.md'
    destination.write_bytes(b'original')
    async def run():
        try:
            await save_upload(UploadFile(filename='new.md', file=BytesIO(b'replacement')), destination)
        except FileExistsError:
            pass
        else:
            raise AssertionError('An existing path must not be overwritten')
    asyncio.run(run())
    assert destination.read_bytes() == b'original'
