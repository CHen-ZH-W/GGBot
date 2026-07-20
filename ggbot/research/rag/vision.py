"""Image-to-text captioning for multimodal RAG."""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any

from ggbot.bus.events import AgentMessage, Attachment, MessageRole


class VisionCaptioner:
    """Generate image captions with the configured chat/vision provider."""

    def __init__(self, provider: Any, *, model: str | None = None) -> None:
        self.provider = provider
        self.model = model

    async def caption_paths(self, paths: list[str | Path]) -> list[dict[str, str]]:
        captions: list[dict[str, str]] = []
        for raw_path in paths:
            path = Path(raw_path).expanduser().resolve()
            if not path.exists():
                captions.append({"path": str(path), "caption": f"[missing image: {path}]"})
                continue
            data_url = self._to_data_url(path)
            message = AgentMessage(
                role=MessageRole.USER,
                content=(
                    "Describe this research-paper image for retrieval. Include visible labels, "
                    "axes, equations, architecture components, dataset names, and conclusions."
                ),
                attachments=[Attachment(type="image_url", url=data_url)],
            )
            try:
                response = await self.provider.chat(
                    [message],
                    tools=None,
                    model=self.model,
                    temperature=0.0,
                    max_tokens=500,
                )
                caption = response.content or ""
            except Exception as exc:
                caption = f"[image caption failed: {exc}]"
            captions.append({"path": str(path), "caption": caption.strip()})
        return captions

    @staticmethod
    def _to_data_url(path: Path) -> str:
        mime = mimetypes.guess_type(str(path))[0] or "image/png"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"
