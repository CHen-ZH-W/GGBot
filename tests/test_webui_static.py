"""Static delivery and style contracts. Interactive behavior is tested in Chromium."""

import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

STATIC = Path(__file__).parents[1] / "ggbot" / "channels" / "webui" / "static"


class Assets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.scripts = []
        self.styles = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "script":
            self.scripts.append(attributes)
        if tag == "link" and attributes.get("rel") == "stylesheet":
            self.styles.append(attributes)


def test_webui_ships_local_application_and_styles():
    assets = Assets()
    assets.feed((STATIC / "index.html").read_text())
    assert [s["src"] for s in assets.scripts if s["src"].startswith("/static/")] == ["/static/ui.js"]
    assert [s["href"] for s in assets.styles if s["href"].startswith("/static/")] == ["/static/app.css"]
    assert (STATIC / "ui.js").stat().st_size > 0
    assert "MIT License" in (STATIC / "ui.LICENSE.txt").read_text()
    imports = re.findall(r'@import url\("(.+?)"\)', (STATIC / "app.css").read_text())
    assert imports
    assert all((STATIC / name).is_file() for name in imports)


def test_webui_preserves_pinned_math_renderer():
    assets = Assets()
    assets.feed((STATIC / "index.html").read_text())
    katex = [a for a in assets.scripts + assets.styles if "katex@" in (a.get("href") or a.get("src"))]
    assert {re.search(r"/dist/(.+)$", a.get("href") or a["src"])[1] for a in katex} == {
        "katex.min.js", "contrib/auto-render.min.js", "katex.min.css",
    }
    assert all(a["integrity"].startswith("sha384-") and a["crossorigin"] == "anonymous" for a in katex)


@pytest.mark.parametrize(("sheet", "selector", "rule"), [
    ("watcher", ".report-run-status-list", "grid-column: 1 / -1"),
    ("watcher", ".watcher-card", "position: relative"),
    ("workflows", ".workflow-run-card", "position: relative"),
    ("papers", ".icon-btn", "position: relative"),
    ("papers", ".papers-table table", "table-layout: fixed"),
    ("papers", ".papers-table tbody tr", "height: 64px"),
    ("papers", ".paper-title-view strong", "-webkit-line-clamp: 2"),
    ("papers", ".papers-table .paper-col-authors", "width: 15%"),
    ("papers", ".paper-collection-picker-menu", "max-height: 280px"),
])
def test_workbench_layout(sheet, selector, rule):
    css = (STATIC / "styles" / f"{sheet}.css").read_text()
    block = css.split(f"\n{selector} {{", 1)[1].split("}", 1)[0]
    assert rule in block
