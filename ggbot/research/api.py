"""Register research routes on the HTTP channel."""

from __future__ import annotations

import logging
from typing import Any

from .routes.paper_imports import register_paper_imports
from .routes.papers import register_papers
from .routes.retrieval import register_retrieval
from .routes.watcher import register_watcher
from .routes.workflows import register_workflows

logger = logging.getLogger(__name__)


def register_routes(gateway: Any) -> None:
    """Register research routes on the gateway's HTTP channel(s).

    Finds the HTTP channel (webui) and attaches FastAPI routes for
    paper CRUD, search, and watcher/workflow operations.
    """
    http_channel = None
    for ch in gateway.channels.values():
        if ch.name == "webui":
            http_channel = ch
            break

    if http_channel is None:
        logger.debug("No webui channel found; skipping research API registration")
        return

    # Get the FastAPI app
    app = getattr(http_channel, "app", None)
    if app is None:
        logger.debug("HTTP channel has no FastAPI app; skipping research API registration")
        return

    if getattr(app.state, "ggbot_research_routes_registered", False):
        logger.debug("Research API routes already registered; skipping")
        return
    app.state.ggbot_research_routes_registered = True

    background_run_manager = getattr(gateway, "_background_run_manager", None)

    # ------------------------------------------------------------------
    # GET /api/research/background-runs
    # ------------------------------------------------------------------
    @app.get("/api/research/background-runs")
    async def list_background_runs(kind: str = "", limit: int = 100):
        if background_run_manager is None:
            return {"runs": [], "count": 0}
        runs = background_run_manager.list_runs(
            kind=kind.strip(),
            limit=max(1, min(500, int(limit))),
        )
        return {"runs": runs, "count": len(runs)}

    register_papers(app, gateway)
    register_paper_imports(app, gateway)
    register_retrieval(app, gateway)
    register_watcher(app, gateway)
    register_workflows(app, gateway)
    logger.info("Research API routes registered")
