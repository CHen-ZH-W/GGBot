"""Register gateway HTTP, WebSocket and static WebUI routes."""

from __future__ import annotations

import asyncio
import json
import re
import secrets
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import (
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from ggbot.bus.events import InboundMessage, OutboundMessage
from ggbot.config import ProviderConfig, default_chat_provider

from .http_models import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    LoginRequest,
    ModelInfo,
    ModelsResponse,
    SessionUpdateRequest,
)
from .http_transport import _extract_data_urls

if TYPE_CHECKING:
    from .http_channel import HTTPChannel


def _chat_input(req: ChatCompletionRequest) -> tuple[str, dict[str, Any]]:
    """Shared text and upload contract. Never replay client data as trusted system instructions."""
    if not req.messages or req.messages[-1].role != "user":
        raise HTTPException(status_code=400, detail="Chat must end with a user message")
    if any(m.role not in {"system", "developer", "user", "assistant"} for m in req.messages):
        raise HTTPException(status_code=400, detail="Unsupported chat message role")
    text, images = _extract_data_urls(req.messages[-1].content)
    meta: dict[str, Any] = {}
    if len(req.messages) > 1:
        meta["client_history"] = [m.model_dump() for m in req.messages[:-1]]
    if req.model != "default":
        meta["model"] = req.model
    if req.temperature is not None:
        meta["temperature"] = req.temperature
    if req.max_tokens is not None:
        meta["max_tokens"] = req.max_tokens
    if images:
        meta["attachments"] = [{"type": a.type, "url": a.url} for a in images]
    return text, meta


def register_http_routes(http_channel: HTTPChannel) -> None:
    app = http_channel._app
    static_dir = Path(__file__).parent / "webui" / "static"

    @app.get("/api/auth/status")
    async def auth_status(request: Request) -> dict[str, bool]:
        return {"required": http_channel._auth_token is not None, "authenticated": http_channel._authenticated(request)}

    @app.post("/api/auth/login")
    async def login(req: LoginRequest, request: Request) -> JSONResponse:
        now = time.time()
        address = request.client.host if request.client else "unknown"
        attempts = [stamp for stamp in http_channel._login_attempts.get(address, []) if stamp > now - 60]
        if len(attempts) >= 10:
            raise HTTPException(status_code=429, detail="Too many login attempts; try again in one minute")
        if http_channel._auth_token is not None and not secrets.compare_digest(req.token.encode(), str(http_channel._auth_token).encode()):
            if len(http_channel._login_attempts) >= 1024:
                http_channel._login_attempts.clear()
            http_channel._login_attempts[address] = [*attempts, now]
            raise HTTPException(status_code=401, detail="Invalid token")
        http_channel._login_attempts.pop(address, None)
        http_channel._browser_sessions = {key: expiry for key, expiry in http_channel._browser_sessions.items() if expiry > now}
        if len(http_channel._browser_sessions) >= 128:
            http_channel._browser_sessions.pop(next(iter(http_channel._browser_sessions)))
        session_id = secrets.token_urlsafe(32)
        http_channel._browser_sessions[session_id] = now + 12 * 60 * 60
        response = JSONResponse({"authenticated": True})
        response.set_cookie("ggbot_session", session_id, max_age=12 * 60 * 60, httponly=True,
                            secure=request.url.scheme == "https", samesite="strict")
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.post("/api/auth/logout")
    async def logout(request: Request) -> JSONResponse:
        session_id = request.cookies.get("ggbot_session", "")
        http_channel._browser_sessions.pop(session_id, None)
        for socket in tuple(http_channel._manager._conns):
            if socket.cookies.get("ggbot_session") == session_id:
                http_channel._manager.disconnect(socket)
                await socket.close(code=1008, reason="Signed out")
        response = JSONResponse({"authenticated": False})
        response.delete_cookie("ggbot_session")
        return response

    # ---- Health ----
    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "version": "0.1.0"}

    def active_provider() -> ProviderConfig:
        loop = getattr(http_channel._gateway, "agent_loop", None)
        config = getattr(loop, "config", None)
        return config.default_provider if config else default_chat_provider()

    # ---- Models (OpenAI-compatible) ----
    @app.get("/v1/models", response_model_exclude_none=True)
    async def list_models(_: None = Depends(http_channel._auth_dependency)) -> ModelsResponse:
        items = [ModelInfo(**item) for item in active_provider().model_catalog()]
        return ModelsResponse(default_model=items[0].id, data=items)

    # ---- Chat completions (OpenAI-compatible) ----
    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        req: ChatCompletionRequest,
        x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
        _: None = Depends(http_channel._auth_dependency),
    ) -> StreamingResponse | JSONResponse:
        session_id = x_session_id or str(uuid.uuid4())
        session_key = f"api:{session_id}"

        cleaned_text, meta = _chat_input(req)

        inbound = InboundMessage(
            text=cleaned_text,
            channel="api",
            chat_id=session_id,
            session_key=session_key,
            metadata=meta,
        )

        if req.stream:
            return StreamingResponse(
                http_channel._stream_chat(session_key, inbound, req.model),
                media_type="text/event-stream",
            )

        # Non-streaming
        chunks: list[str] = []

        async def collect(out: OutboundMessage) -> None:
            chunks.append(out.text)

        await http_channel._run_through_gateway(inbound, collect)
        full_text = "".join(chunks)

        return JSONResponse(
            content=ChatCompletionResponse(
                id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
                created=int(time.time()),
                model=req.model,
                choices=[
                    ChatCompletionChoice(
                        message=ChatMessage(role="assistant", content=full_text),
                        finish_reason="stop",
                    )
                ],
            ).model_dump(mode="json")
        )

    # ---- Chat completions (multipart/form-data) ----
    @app.post("/v1/chat/completions/upload", response_model=None)
    async def chat_completions_upload(
        payload: str = Form(..., description="JSON ChatCompletionRequest"),
        file: UploadFile | None = File(default=None),
        x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
        _: None = Depends(http_channel._auth_dependency),
    ) -> StreamingResponse | JSONResponse:
        """Chat completions with optional file upload via multipart/form-data.

        - ``payload``: JSON string matching ChatCompletionRequest schema
        - ``file``: optional file to attach as media
        """
        try:
            req_data = json.loads(payload)
        except json.JSONDecodeError as e:
            raise HTTPException(status_code=400, detail=f"Invalid payload JSON: {e}") from e

        try:
            req = ChatCompletionRequest.model_validate(req_data)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail="Invalid chat completion payload") from exc
        session_id = x_session_id or str(uuid.uuid4())
        session_key = f"api:{session_id}"

        cleaned_text, meta = _chat_input(req)

        # Handle uploaded file
        if file is not None and file.filename:
            _, dest, _ = await http_channel._store_upload(file)
            meta.setdefault("attachments", []).append({
                "type": "file",
                "url": str(dest),
                "filename": file.filename,
            })
            # Fallback: if text is empty after extraction, add a hint
            if not cleaned_text.strip():
                cleaned_text = f"[User uploaded file: {file.filename}]"

        inbound = InboundMessage(
            text=cleaned_text,
            channel="api",
            chat_id=session_id,
            session_key=session_key,
            metadata=meta,
        )

        if req.stream:
            return StreamingResponse(
                http_channel._stream_chat(session_key, inbound, req.model),
                media_type="text/event-stream",
            )

        chunks: list[str] = []

        async def collect(out: OutboundMessage) -> None:
            chunks.append(out.text)

        await http_channel._run_through_gateway(inbound, collect)
        full_text = "".join(chunks)

        return JSONResponse(
            content=ChatCompletionResponse(
                id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
                created=int(time.time()),
                model=req.model,
                choices=[
                    ChatCompletionChoice(
                        message=ChatMessage(role="assistant", content=full_text),
                        finish_reason="stop",
                    )
                ],
            ).model_dump(mode="json")
        )

    # ---- File upload ----
    @app.post("/api/upload")
    async def upload_file(
        file: UploadFile = File(...),
        _: None = Depends(http_channel._auth_dependency),
    ) -> dict[str, Any]:
        file_id, _, size = await http_channel._store_upload(file)
        return {
            "file_id": file_id,
            "filename": file.filename or "unknown",
            "size": size,
        }

    # ---- Session introspection ----
    @app.get("/api/sessions")
    async def list_sessions(_: None = Depends(http_channel._auth_dependency)) -> dict[str, Any]:
        mgr = http_channel._get_session_manager()
        gateway = http_channel._gateway
        agent_loop = getattr(gateway, "agent_loop", None) if gateway is not None else None
        sessions: list[dict[str, Any]] = []
        if mgr is not None:
            for key in mgr.store.list_sessions():
                if key.startswith("webui:"):
                    chat_id = key.split(":", 1)[1] if ":" in key else key
                    session = mgr.store.load(key)
                    msg_count = len(session.messages) if session else 0
                    if msg_count == 0:
                        continue
                    if session is not None and not http_channel._metadata_title(session):
                        http_channel._start_webui_session_title_task(
                            chat_id,
                            http_channel._first_user_message(session),
                        )
                    runtime_status = (
                        agent_loop.get_session_status(key)
                        if agent_loop is not None
                        and hasattr(agent_loop, "get_session_status")
                        else {"status": "IDLE"}
                    )
                    override = session.metadata.get("model_override")
                    sessions.append({
                        "session_key": key,
                        "chat_id": chat_id,
                        **({"model_override": active_provider().model_id(override)} if override else {}),
                        "message_count": msg_count,
                        "title": http_channel._session_title(session, chat_id)
                        if session
                        else f"Chat {chat_id[:8]}",
                        "title_source": http_channel._title_source(session)
                        if session
                        else "placeholder",
                        "active": runtime_status.get("status") == "RUNNING",
                    })
        return {"sessions": sessions}

    @app.get("/api/sessions/{session_key}/messages")
    async def get_messages(session_key: str, _: None = Depends(http_channel._auth_dependency)) -> dict[str, Any]:
        gateway = http_channel._gateway
        messages: list[dict[str, Any]] = []
        if gateway is not None:
            agent_loop = getattr(gateway, "agent_loop", None)
            if agent_loop is not None:
                mgr = getattr(agent_loop, "session_manager", None)
                if mgr is not None:
                    session = mgr.store.load(session_key)
                    if session is not None:
                        for m in session.messages:
                            role = m.role.value if hasattr(m.role, "value") else str(m.role)
                            msg = {"role": role, "content": m.content}
                            if m.metadata:
                                msg["metadata"] = dict(m.metadata)
                            name = getattr(m, "name", None)
                            if role == "tool" and name:
                                msg["tool"] = name
                            tcs = getattr(m, "tool_calls", None)
                            if tcs:
                                msg["tool"] = ", ".join(tc.name for tc in tcs)
                            messages.append(msg)
        return {"session_key": session_key, "messages": messages}

    @app.delete("/api/sessions/{session_key}")
    async def delete_session(session_key: str, _: None = Depends(http_channel._auth_dependency)) -> dict[str, Any]:
        if not session_key.startswith("webui:"):
            raise HTTPException(status_code=400, detail="Only webui sessions can be deleted here")
        gateway = http_channel._gateway
        if gateway is None:
            raise HTTPException(status_code=503, detail="Gateway not available")
        agent_loop = getattr(gateway, "agent_loop", None)
        mgr = getattr(agent_loop, "session_manager", None) if agent_loop is not None else None
        if mgr is None:
            raise HTTPException(status_code=503, detail="Session manager not available")
        await http_channel._cancel_webui_session(session_key)
        deleted = mgr.delete(session_key)
        return {"session_key": session_key, "deleted": deleted}

    @app.patch("/api/sessions/{session_key}")
    async def update_session(
        session_key: str,
        req: SessionUpdateRequest,
        _: None = Depends(http_channel._auth_dependency),
    ) -> dict[str, Any]:
        if not session_key.startswith("webui:"):
            raise HTTPException(status_code=400, detail="Only webui sessions can be updated here")
        if req.title is None:
            raise HTTPException(status_code=400, detail="No update fields provided")
        session = http_channel._update_webui_session_title(session_key, req.title)
        chat_id = session_key.split(":", 1)[1] if ":" in session_key else session_key
        return {
            "session_key": session_key,
            "chat_id": chat_id,
            "title": http_channel._session_title(session, chat_id),
            "title_source": http_channel._title_source(session),
        }

    @app.get("/api/settings")
    async def get_settings(_: None = Depends(http_channel._auth_dependency)) -> dict[str, Any]:
        return {
            "version": "0.1.0",
            "channels": ["cli", "webui", "api"],
        }

    # ---- Cron API ----
    @app.get("/api/cron")
    async def list_cron_jobs(_: None = Depends(http_channel._auth_dependency)) -> dict[str, Any]:
        gateway = http_channel._gateway
        if gateway is None:
            return {"jobs": []}
        jobs = gateway.cron_manager.list_jobs()
        return {"jobs": [j.to_dict() for j in jobs]}

    @app.post("/api/cron/add")
    async def add_cron_job(
        chat_id: str = Form(...),
        channel: str = Form(default="webui"),
        text: str = Form(...),
        _: None = Depends(http_channel._auth_dependency),
        interval_seconds: int = Form(default=3600),
    ) -> dict[str, Any]:
        gateway = http_channel._gateway
        if gateway is None:
            raise HTTPException(status_code=503, detail="Gateway not available")
        job = gateway.cron_manager.add_job(
            chat_id=chat_id,
            channel=channel,
            text=text,
            interval_seconds=interval_seconds,
        )
        return {"job": job.to_dict()}

    @app.post("/api/cron/remove/{job_id}")
    async def remove_cron_job(job_id: str, _: None = Depends(http_channel._auth_dependency)) -> dict[str, Any]:
        gateway = http_channel._gateway
        if gateway is None:
            raise HTTPException(status_code=503, detail="Gateway not available")
        ok = gateway.cron_manager.remove_job(job_id)
        return {"removed": ok}

    # ---- WebSocket ----
    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        if not http_channel._trusted_host(websocket) or not http_channel._same_origin(websocket) or not http_channel._authenticated(websocket):
            await websocket.close(code=1008, reason="Authentication or origin rejected")
            return
        await http_channel._manager.connect(websocket)
        try:
            while True:
                raw = await websocket.receive_text()
                if not http_channel._authenticated(websocket):
                    await websocket.close(code=1008, reason="Session expired")
                    break
                if len(raw.encode()) > 1024 * 1024:
                    await websocket.close(code=1009, reason="Message is too large")
                    break
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    await http_channel._manager.send_json(
                        websocket, {"type": "error", "text": "Invalid JSON"}
                    )
                    continue

                if not isinstance(data, dict):
                    await http_channel._manager.send_json(websocket, {"type": "error", "text": "Expected a JSON object"})
                    continue

                msg_type = data.get("type")
                chat_id = str(data.get("chat_id") or "default")
                if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", chat_id):
                    await http_channel._manager.send_json(websocket, {"type": "error", "text": "Invalid chat id"})
                    continue

                if msg_type == "chat":
                    text = data.get("text", "")
                    file_ids = data.get("file_ids", [])
                    model = data.get("model")
                    if model is not None and model not in ["default", *active_provider().model_ids]:
                        await http_channel._manager.send_json(websocket, {
                            "type": "error", "chat_id": chat_id, "text": "Unknown chat model",
                        })
                        continue
                    if not isinstance(text, str) or not isinstance(file_ids, list) or len(file_ids) > 8:
                        await http_channel._manager.send_json(websocket, {"type": "error", "chat_id": chat_id, "text": "Invalid chat message"})
                        continue
                    if any(not isinstance(fid, str) or fid not in http_channel._uploads or not http_channel._uploads[fid].is_file() for fid in file_ids):
                        await http_channel._manager.send_json(websocket, {"type": "error", "chat_id": chat_id, "text": "Attachment expired; upload it again"})
                        continue
                    if not text.strip() and not file_ids:
                        continue
                    if len(http_channel._websocket_tasks) >= 64 and not text.strip().startswith("/stop"):
                        await http_channel._manager.send_json(
                            websocket, {"type": "error", "chat_id": chat_id, "text": "Too many pending messages; wait for a run to finish"},
                        )
                        continue
                    http_channel._deleted_webui_sessions.discard(f"webui:{chat_id}")
                    inbound = InboundMessage(
                        text=text or "Please read the attached file.",
                        channel="webui",
                        chat_id=chat_id,
                        metadata={**({"model": model} if model else {}), "attachments": [
                            {"type": "file", "url": str(http_channel._uploads[fid]), "filename": http_channel._upload_names[fid]}
                            for fid in file_ids
                        ]},
                    )
                    # Keep receiving control commands and other conversations
                    # while the Agent runs. Work survives a browser reconnect;
                    # channel shutdown or session deletion owns cancellation.
                    task = asyncio.create_task(
                        http_channel._process_websocket_chat(websocket, inbound),
                        name=f"webui-dispatch:{chat_id}",
                    )
                    http_channel._websocket_tasks.add(task)
                    task.add_done_callback(http_channel._websocket_tasks.discard)
                elif msg_type == "attach":
                    # Client is re-attaching to a chat after reconnect
                    await http_channel._manager.send_json(
                        websocket,
                        {"type": "system", "chat_id": chat_id, "text": "Attached."},
                    )
                else:
                    await http_channel._manager.send_json(
                        websocket,
                        {"type": "error", "text": f"Unknown type: {msg_type}"},
                    )
        except WebSocketDisconnect:
            pass
        finally:
            http_channel._manager.disconnect(websocket)

    # ---- Static SPA ----
    index_path = static_dir / "index.html"
    if index_path.exists():
        @app.get("/")
        async def serve_index() -> HTMLResponse:
            return HTMLResponse(content=index_path.read_text(encoding="utf-8"))

        # Serve other static files if they exist
        if static_dir.exists():
            app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
