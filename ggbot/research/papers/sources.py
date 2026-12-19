"""Validate, download and manage paper source files."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import re
import shutil
import socket
import tempfile
import uuid
from pathlib import Path

import httpx

from ggbot.research.pdf import PDFDependencyError, extract_pdf

from .article_assets import article_directory, image_format, image_references, local_article_images, markdown_image_files
from .article_download import save_article

logger = logging.getLogger(__name__)


ALLOWED_PAPER_EXTENSIONS = frozenset({".pdf", ".md", ".markdown"})


_PAPER_DOWNLOAD_RETRY_DELAYS = (0.5, 1.5)


_PAPER_DOWNLOAD_TIMEOUT = httpx.Timeout(30.0, connect=10.0)


_BLOCKED_HOST_PATTERNS = [
    re.compile(r"^localhost$", re.I),
    re.compile(r"^127\."),
    re.compile(r"^10\."),
    re.compile(r"^172\.(1[6-9]|2[0-9]|3[01])\."),
    re.compile(r"^192\.168\."),
    re.compile(r"^169\.254\."),
    re.compile(r"^0\."),
    re.compile(r"^::1$"),
    re.compile(r"^fc00:"),
    re.compile(r"^fe80:"),
]


def validate_paper_path(path: str | Path) -> Path:
    source = Path(path).expanduser()
    if source.suffix.lower() not in ALLOWED_PAPER_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_PAPER_EXTENSIONS))
        raise ValueError(f"Only PDF and Markdown papers can be imported ({allowed})")
    if not source.exists():
        raise FileNotFoundError(f"Paper file not found: {source}")
    if not source.is_file():
        raise ValueError(f"Paper path is not a file: {source}")
    return source


def extract_paper_text(path: str | Path) -> str:
    source = validate_paper_path(path)
    if source.suffix.lower() != ".pdf":
        return source.read_text(encoding="utf-8", errors="replace")
    try:
        return extract_pdf(source).text
    except PDFDependencyError:
        raise


class PaperSourceDownloadError(OSError):
    """A paper URL could not be downloaded after transport retries."""


async def download_paper_source(url: str, destination_dir: Path, *, research=None) -> Path:
    destination_dir.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(timeout=_PAPER_DOWNLOAD_TIMEOUT, follow_redirects=False) as client:
        resp = await _download_response_with_retries(client, url)
        resp.raise_for_status()
        suffix = (Path(resp.request.url.path).suffix or Path(httpx.URL(url).path).suffix).lower()
        content_type = resp.headers.get("content-type", "").lower()
        resolved_suffix = ".pdf" if resp.content.startswith(b"%PDF-") else _remote_source_suffix(suffix, content_type)
        if not resolved_suffix:
            raise ValueError("source_url must point to a PDF, Markdown, or HTML article page")
        if resolved_suffix != ".pdf":
            async def fetch_resource(resource_url: str, limit: int) -> httpx.Response:
                return await _download_response_with_retries(client, resource_url, max_bytes=limit)

            return await save_article(
                resp, url=url, destination=destination_dir, fetch=fetch_resource, research=research,
                is_html="html" in content_type or (
                    suffix in {".htm", ".html"} and "markdown" not in content_type
                    and "text/plain" not in content_type
                ),
            )
        dest = destination_dir / f"remote-{uuid.uuid4().hex[:12]}{resolved_suffix}"
        dest.write_bytes(resp.content)
    return dest


async def _download_response_with_retries(
    client: httpx.AsyncClient,
    url: str,
    *, max_bytes: int | None = None,
) -> httpx.Response:
    _validate_remote_url(url)
    attempts = len(_PAPER_DOWNLOAD_RETRY_DELAYS) + 1
    for attempt in range(1, attempts + 1):
        try:
            return await _download_response_once(client, url, max_bytes=max_bytes)
        except httpx.TransportError as exc:
            detail = _exception_summary(exc)
            if attempt >= attempts:
                if max_bytes is not None:
                    raise
                raise PaperSourceDownloadError(
                    f"Could not download paper source {url} after {attempts} attempts: "
                    f"{detail}. Check network and HTTPS proxy settings."
                ) from exc
            delay = _PAPER_DOWNLOAD_RETRY_DELAYS[attempt - 1]
            logger.warning(
                "Paper source download attempt %d/%d failed for %s; "
                "retrying in %.1fs: %s",
                attempt,
                attempts,
                url,
                delay,
                detail,
            )
            await asyncio.sleep(delay)
    raise AssertionError("paper download retry loop exited unexpectedly")


async def _download_response_once(
    client: httpx.AsyncClient,
    url: str,
    *, max_bytes: int | None,
) -> httpx.Response:
    headers = {"User-Agent": "ggbot/0.1"}
    for _hop in range(6):
        if max_bytes is None:
            resp = await client.get(url, headers=headers)
        else:
            async with client.stream("GET", url, headers=headers) as resp:
                if not resp.is_redirect:
                    resp.raise_for_status()
                    body = bytearray()
                    async for chunk in resp.aiter_bytes(chunk_size=65536):
                        if len(body) + len(chunk) > max_bytes:
                            raise ValueError(f"Resource exceeds {max_bytes} bytes")
                        body.extend(chunk)
                    return httpx.Response(
                        resp.status_code, request=resp.request, content=bytes(body),
                        headers={"content-type": resp.headers.get("content-type", "")},
                    )
        if not resp.is_redirect:
            return resp
        location = resp.headers.get("location")
        if not location:
            raise ValueError("Redirect target is missing")
        url = str(resp.request.url.join(location))
        _validate_remote_url(url)
    raise ValueError("Too many redirects while downloading paper")


def _validate_remote_url(url: str) -> None:
    if not url.startswith(("http://", "https://")):
        raise ValueError("source_url must start with http:// or https://")
    if _is_blocked_host(url):
        raise ValueError("source_url points to a blocked internal address")


def _exception_summary(exc: BaseException) -> str:
    message = str(exc).strip()
    name = type(exc).__name__
    return f"{name}: {message}" if message else name


def _remote_source_suffix(path_suffix: str, content_type: str) -> str:
    suffix = path_suffix.lower()
    content_type = content_type.lower()
    if "html" in content_type or "markdown" in content_type:
        return ".md"
    if "pdf" in content_type:
        return ".pdf"
    if suffix in ALLOWED_PAPER_EXTENSIONS:
        return suffix
    if suffix in {".htm", ".html"}:
        return ".md"
    if "text/plain" in content_type:
        return ".md"
    return ""


def _resolve_source_path(path: str | Path | None, workspace: Path | None) -> Path | None:
    if path is None:
        return None
    source = Path(path).expanduser()
    if source.is_absolute() or workspace is None:
        return source
    return (workspace / source).resolve()


def _copy_into_paper_library(source: Path, workspace: Path) -> Path:
    source = source.resolve()
    destination_dir = workspace / "research" / "papers" / "files"
    destination_dir.mkdir(parents=True, exist_ok=True)
    try:
        source.relative_to(destination_dir.resolve())
        return source
    except ValueError:
        pass
    bundle = article_directory(source)
    images = markdown_image_files(source) if bundle is None and source.suffix.lower() in {".md", ".markdown"} else {}
    if bundle is not None or images:
        dest = destination_dir / f"web-{uuid.uuid4().hex}"
        with tempfile.TemporaryDirectory(dir=destination_dir) as scratch:
            staged = Path(scratch) / "article"
            staged.mkdir()
            if bundle is not None:
                for name in ("article.md", "source.md", "source.html", "manifest.json"):
                    entry = bundle / name
                    if entry.is_file() and not entry.is_symlink():
                        shutil.copy2(entry, staged / name)
                for image in local_article_images(source):
                    (staged / "assets").mkdir(exist_ok=True)
                    shutil.copy2(image, staged / "assets" / image.name)
            else:
                # Keep the supplied Markdown byte-for-byte so source line/character
                # locations also refer to the user's original file.
                shutil.copy2(source, staged / "article.md")
                (staged / "assets").mkdir()
                entries = []
                for i, (reference, image) in enumerate(images.items(), 1):
                    data = image.read_bytes()
                    extension, mime = image_format(data)
                    target = f"assets/{i:03d}.{extension}"
                    (staged / target).write_bytes(data)
                    entries.append(dict(reference=reference, path=target, media_type=mime, bytes=len(data)))
                references = image_references((staged / "article.md").read_text(encoding="utf-8", errors="replace"))
                missing = [dict(reference=ref, error="Image not supplied with the Markdown file")
                           for ref in dict.fromkeys(item.url for item in references) if ref not in images]
                manifest = dict(url="", source=source.name, document="article.md",
                                assets=entries + missing, assets_complete=not missing, warnings=[])
                (staged / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            staged.rename(dest)
        return dest / "article.md"
    dest = destination_dir / f"paper-{uuid.uuid4().hex[:12]}{source.suffix.lower()}"
    shutil.copy2(source, dest)
    return dest


def _delete_managed_paper_file(source_path: str | Path, workspace: Path | None) -> bool:
    """Delete a replaced source only when it belongs to the managed paper library."""
    if workspace is None:
        return False
    try:
        source = Path(source_path).expanduser().resolve()
        library = (workspace / "research" / "papers" / "files").resolve()
        source.relative_to(library)
        if not source.is_file():
            return False
        bundle = article_directory(source)
        if bundle is not None and bundle.parent == library:
            shutil.rmtree(bundle)
        else:
            source.unlink()
        return True
    except (OSError, ValueError):
        return False


def _delete_duplicate_managed_source(
    source_path: str | Path | None,
    workspace: Path | None,
) -> bool:
    """Delete only transient upload/download files already inside the managed library."""
    if source_path is None or workspace is None:
        return False
    try:
        source = Path(source_path).expanduser().resolve()
        library = (workspace / "research" / "papers" / "files").resolve()
        source.relative_to(library)
    except (OSError, ValueError):
        return False
    if not source.name.startswith(("upload-", "remote-")):
        return False
    try:
        source.unlink()
        return True
    except OSError:
        return False


def _is_blocked_host(url: str) -> bool:
    try:
        parsed = httpx.URL(url)
        host = parsed.host
    except Exception:
        return True
    if host is None:
        return True
    for pattern in _BLOCKED_HOST_PATTERNS:
        if pattern.search(host):
            return True
    try:
        addr_info = socket.getaddrinfo(host, None)
        for _family, _socktype, _proto, _canonname, sockaddr in addr_info:
            try:
                ip_obj = ipaddress.ip_address(sockaddr[0])
            except ValueError:
                continue
            if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local:
                return True
    except Exception:
        return True
    return False
