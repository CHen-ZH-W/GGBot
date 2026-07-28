"""Web tools — search and fetch web content."""

from __future__ import annotations

import html
import ipaddress
import logging
import re
from typing import Any

import httpx

from ggbot.bus.events import ToolResult
from ggbot.tools.base import Tool, ToolContext

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# SSRF protection
# ---------------------------------------------------------------------------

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


def _is_blocked_host(url: str) -> bool:
    """Check if a URL points to a blocked/internal address.

    Performs both string-based and DNS-resolution-based checks to
    mitigate DNS rebinding attacks.
    """
    try:
        parsed = httpx.URL(url)
        host = parsed.host
    except Exception:
        return True

    # 1. String-based checks
    for pattern in _BLOCKED_HOST_PATTERNS:
        if pattern.search(host):
            return True

    # 2. DNS resolution check — mitigates DNS rebinding
    try:
        import socket

        addr_info = socket.getaddrinfo(host, None)
        for _family, _socktype, _proto, _canonname, sockaddr in addr_info:
            ip = sockaddr[0]
            try:
                ip_obj = ipaddress.ip_address(ip)
                if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local:
                    return True
            except ValueError:
                continue
    except Exception:
        # If DNS fails, block to be safe
        return True

    return False


def _is_safe_redirect(response: httpx.Response) -> bool:
    """Check if a redirect target is safe (not internal)."""
    location = response.headers.get("location")
    if not location:
        return True
    # Resolve relative URLs
    next_url = str(response.request.url.join(location))
    if not next_url.startswith(("http://", "https://")):
        return False
    return not _is_blocked_host(next_url)


# ---------------------------------------------------------------------------
# WebFetchTool
# ---------------------------------------------------------------------------


class WebFetchTool(Tool):
    """Fetch the text content of a web page."""

    @property
    def name(self) -> str:
        return "web_fetch"

    @property
    def description(self) -> str:
        return (
            "Fetch the content of a web page as plain text. "
            "Useful for reading documentation, articles, or API docs."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Full URL to fetch",
                },
                "max_length": {
                    "type": "integer",
                    "description": "Maximum characters to return (default 8000)",
                    "default": 8000,
                },
            },
            "required": ["url"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        url = arguments.get("url", "")
        max_length = int(arguments.get("max_length", 8000))

        if not url.startswith(("http://", "https://")):
            return _error("URL must start with http:// or https://")

        if _is_blocked_host(url):
            return _error("URL points to a blocked internal address (SSRF protection).")

        try:
            async with httpx.AsyncClient(
                timeout=15.0, follow_redirects=False
            ) as client:
                resp = await client.get(url, headers={"User-Agent": "ggbot/0.1"})

                # Manual redirect handling with per-hop safety check
                redirect_count = 0
                max_redirects = 5
                while resp.is_redirect and redirect_count < max_redirects:
                    if not _is_safe_redirect(resp):
                        return _error(
                            "Redirect blocked: target is an internal address (SSRF protection)."
                        )
                    next_request = resp.next_request
                    if next_request is None:
                        return _error("Redirect target is missing.")
                    resp = await client.send(next_request)
                    redirect_count += 1

                if resp.is_redirect:
                    return _error("Too many redirects.")

                resp.raise_for_status()
                content_type = resp.headers.get("content-type", "").lower()
                if "text/html" in content_type:
                    text = _html_to_text(resp.text)
                else:
                    text = resp.text
                if len(text) > max_length:
                    text = text[:max_length] + f"\n\n... ({len(text) - max_length} more chars)"

                # Wrap in untrusted marker to prevent prompt injection
                output = (
                    f"<untrusted_web_content source={str(resp.request.url)}>\n"
                    f"{text}\n"
                    f"</untrusted_web_content>"
                )
                return ToolResult(
                    tool_call_id="",
                    name=self.name,
                    output=output,
                    is_error=False,
                )
        except httpx.TimeoutException:
            return _error("Request timed out after 15 seconds.")
        except httpx.HTTPStatusError as exc:
            return _error(f"HTTP {exc.response.status_code}: {exc.response.reason_phrase}")
        except Exception as exc:
            return _error(str(exc))


# ---------------------------------------------------------------------------
# WebSearchTool
# ---------------------------------------------------------------------------


class WebSearchTool(Tool):
    """Search the web using DuckDuckGo Lite (no API key required)."""

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return (
            "Search the web for information. "
            "Returns a list of result titles, URLs and snippets."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query",
                },
                "num_results": {
                    "type": "integer",
                    "description": "Number of results to return (default 5, max 10)",
                    "default": 5,
                },
            },
            "required": ["query"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        query = arguments.get("query", "")
        num_results = min(int(arguments.get("num_results", 5)), 10)

        if not query:
            return _error("Empty search query.")

        try:
            async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
                resp = await client.get(
                    "https://lite.duckduckgo.com/lite/",
                    params={"q": query, "kl": "wt-wt"},
                    headers={"User-Agent": "ggbot/0.1"},
                )
                resp.raise_for_status()
                results = _parse_ddg_lite(resp.text, num_results)
                if not results:
                    return ToolResult(
                        tool_call_id="",
                        name=self.name,
                        output="No results found.",
                        is_error=False,
                    )
                lines = []
                for i, r in enumerate(results, 1):
                    lines.append(f"{i}. {r['title']}")
                    lines.append(f"   URL: {r['url']}")
                    if r.get("snippet"):
                        lines.append(f"   {r['snippet']}")
                    lines.append("")
                return ToolResult(
                    tool_call_id="",
                    name=self.name,
                    output="\n".join(lines).strip(),
                    is_error=False,
                )
        except httpx.TimeoutException:
            return _error("Search request timed out after 15 seconds.")
        except Exception as exc:
            return _error(str(exc))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _error(msg: str) -> ToolResult:
    return ToolResult(tool_call_id="", name="", output=msg, is_error=True)


def _html_to_text(html_text: str) -> str:
    """Very basic HTML-to-text conversion."""
    # Remove script/style
    text = re.sub(r"<script[^>]*>[\s\S]*?</script>", "", html_text, flags=re.I)
    text = re.sub(r"<style[^>]*>[\s\S]*?</style>", "", text, flags=re.I)
    # Replace block elements with newlines
    text = re.sub(r"</(p|div|h[1-6]|li|tr|pre|blockquote)>", "\n", text, flags=re.I)
    text = re.sub(r"<(br|hr)\s*/?>", "\n", text, flags=re.I)
    # Strip remaining tags
    text = re.sub(r"<[^>]+>", "", text)
    # Unescape HTML entities
    text = html.unescape(text)
    # Collapse whitespace
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(line for line in lines if line)
    return text


def _parse_ddg_lite(html_text: str, limit: int) -> list[dict[str, str]]:
    """Parse DuckDuckGo Lite result page."""
    results: list[dict[str, str]] = []
    # DDG lite uses table rows with result links
    # Pattern: <a rel="nofollow" href="...">Title</a> ... <td class="result-snippet">snippet</td>
    rows = re.findall(
        r'<tr[^>]*>.*?<a[^>]+href="([^"]+)"[^>]*>([^<]+)</a>.*?'
        r'<td[^>]*class="result-snippet"[^>]*>(.*?)</td>.*?</tr>',
        html_text,
        re.S | re.I,
    )
    for url, title, snippet in rows[:limit]:
        # Clean snippet
        snippet = re.sub(r"<[^>]+>", "", snippet)
        snippet = html.unescape(snippet).strip()
        results.append({"url": html.unescape(url), "title": html.unescape(title).strip(), "snippet": snippet})
    return results
