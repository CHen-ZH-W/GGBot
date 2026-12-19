"""HTTP access checks, attachment parsing and WebSocket connections."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from typing import Any

from fastapi import Request, WebSocket
from fastapi.responses import JSONResponse

from ggbot.bus.events import Attachment

logger = logging.getLogger(__name__)


_DATA_URL_RE = re.compile(
    r"data:(?P<mime>[^;]+);base64,(?P<data>[A-Za-z0-9+/=]+)",
    re.IGNORECASE,
)


_IMAGE_MIMES: frozenset[str] = frozenset({
    "image/png", "image/jpeg", "image/jpg", "image/gif", "image/webp", "image/bmp",
})


def _extract_data_urls(text: str) -> tuple[str, list[Attachment]]:
    """Extract base64 data-URL images from message content.

    Returns a tuple of (cleaned_text, attachments).  Data URLs that look
    like images are removed from the text and returned as Attachment
    objects.  Non-image data URLs are left in the text untouched.
    """
    attachments: list[Attachment] = []

    def _replace(match: re.Match[str]) -> str:
        mime = match.group("mime").lower()
        if mime in _IMAGE_MIMES:
            attachments.append(Attachment(type="image_url", url=match.group(0)))
            return "[image]"
        return match.group(0)

    cleaned = _DATA_URL_RE.sub(_replace, text)
    return cleaned, attachments


class _HTTPAccessMiddleware:
    """One boundary for built-in and runtime-registered HTTP routes."""

    def __init__(self, app: Any, channel: Any) -> None:
        self.app = app
        self.channel = channel

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        if not self.channel._trusted_host(request):
            await JSONResponse({"detail": "Untrusted Host header"}, status_code=400)(scope, receive, send)
            return
        path = scope.get("path", "")
        public = path in {"/", "/health", "/api/auth/status", "/api/auth/login"} or path.startswith("/static/")
        if not public and not self.channel._authenticated(request):
            await JSONResponse({"detail": "Authentication required"}, status_code=401)(scope, receive, send)
            return
        if request.method not in {"GET", "HEAD", "OPTIONS"} and not self.channel._same_origin(request):
            await JSONResponse({"detail": "Cross-origin request rejected"}, status_code=403)(scope, receive, send)
            return

        # Bound the entire body before the multipart parser can spool arbitrary
        # input to disk. This also covers chunked requests without Content-Length.
        limit = int(self.channel.config.get("max_request_bytes", 64 * 1024 * 1024))
        try:
            content_length = int(request.headers.get("content-length", "0"))
        except ValueError:
            content_length = limit + 1
        chunks: list[bytes] = []
        size = 0
        if content_length <= limit:
            while True:
                event = await receive()
                if event["type"] == "http.disconnect":
                    return
                body = event.get("body", b"")
                size += len(body)
                if size > limit:
                    break
                chunks.append(body)
                if not event.get("more_body", False):
                    break
        if content_length > limit or size > limit:
            await JSONResponse({"detail": "Request body is too large"}, status_code=413)(scope, receive, send)
            return
        body = b"".join(chunks)
        delivered = False

        async def replay() -> Any:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        async def response_send(event: Any) -> None:
            if event["type"] == "http.response.start":
                event.setdefault("headers", []).extend([
                    (b"x-content-type-options", b"nosniff"),
                    (b"referrer-policy", b"same-origin"),
                ])
            await send(event)

        await self.app(scope, replay, response_send)


class _ConnectionManager:
    """Tracks active WebSocket connections."""

    def __init__(self, *, send_timeout_seconds: float = 1.0, authorize: Callable[[Any], bool] | None = None) -> None:
        self._conns: set[WebSocket] = set()
        self._send_timeout_seconds = max(0.1, float(send_timeout_seconds))
        self._authorize = authorize

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._conns.add(websocket)
        logger.debug("WebSocket connected, total=%d", len(self._conns))

    def disconnect(self, websocket: WebSocket) -> None:
        self._conns.discard(websocket)
        logger.debug("WebSocket disconnected, total=%d", len(self._conns))

    async def send_json(self, websocket: WebSocket, data: dict[str, Any]) -> None:
        await self._send_json_bounded(websocket, data)

    async def _send_json_bounded(
        self,
        websocket: WebSocket,
        data: dict[str, Any],
    ) -> bool:
        try:
            if self._authorize is not None and not self._authorize(websocket):
                self.disconnect(websocket)
                await asyncio.wait_for(websocket.close(code=1008, reason="Session expired"), timeout=0.25)
                return False
            await asyncio.wait_for(
                websocket.send_json(data),
                timeout=self._send_timeout_seconds,
            )
            return True
        except TimeoutError:
            logger.warning(
                "WebSocket send timed out after %.2fs for event=%s; "
                "disconnecting stalled connection",
                self._send_timeout_seconds,
                data.get("type", "unknown"),
            )
        except Exception:
            logger.debug("WebSocket send failed, disconnecting", exc_info=True)
        self.disconnect(websocket)
        close = getattr(websocket, "close", None)
        if callable(close):
            try:
                await asyncio.wait_for(close(code=1011), timeout=0.25)
            except Exception:
                pass
        return False

    async def broadcast_json(self, data: dict[str, Any]) -> None:
        # Sending yields to the event loop, where another WebSocket may connect
        # or disconnect. Use a stable snapshot and send concurrently so one
        # stale socket cannot head-of-line block every healthy browser.
        connections = tuple(self._conns)
        if not connections:
            return
        await asyncio.gather(*(
            self._send_json_bounded(websocket, data)
            for websocket in connections
        ))
