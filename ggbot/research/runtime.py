"""Research runtime assembly — mounts research capabilities onto ggbot.

Usage in ``_build_gateway()``::

    from ggbot.research import register_research_runtime
    register_research_runtime(gateway, config)

This function is the single entry point that wires up:

- **Research profile** — injects user research preferences into ContextBuilder
- **Workspace storage** — creates research directories under the workspace
- **Local RAG tools** — embedded JSONL/BM25 paper knowledge base
- **HTTP routes** — registers paper/watcher/workflow API routes on HTTPChannel
- **Commands** — registers /paper, /watcher, /workflow prefix commands
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ggbot.research.profile import ResearchProfile

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Research workspace paths
# ---------------------------------------------------------------------------

RESEARCH_DIRS = [
    "research/profile",
    "research/memory",
    "research/papers",
    "research/evidence",
    "research/plans",
    "research/watcher/digests",
    "research/workflows/deepresearch",
]


def _ensure_research_dirs(workspace: Path) -> None:
    """Create research storage directories under the workspace."""
    for sub in RESEARCH_DIRS:
        (workspace / sub).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Main assembly function
# ---------------------------------------------------------------------------


def register_research_runtime(gateway: Any, config: Any) -> None:
    """Mount all research capabilities onto the existing ggbot runtime.

    This function wires research profile injection, workspace storage,
    and HTTP API routes into the Gateway, AgentLoop, and channels.

    Parameters
    ----------
    gateway : Gateway
        The running Gateway instance.
    config : GGBotConfig
        The current configuration.
    """
    workspace = config.workspace_path

    # 1. Ensure workspace directories exist
    _ensure_research_dirs(workspace)
    logger.info("Research workspace initialised at %s", workspace / "research")

    # 2. Load research profile
    profile_path = getattr(getattr(config, "research", None), "profile_path", None)
    if profile_path:
        configured_profile = Path(profile_path).expanduser()
        if not configured_profile.is_absolute():
            configured_profile = workspace / configured_profile
        profile = ResearchProfile(configured_profile)
    else:
        profile = ResearchProfile(workspace / "research" / "profile" / "profile.yaml")
    logger.info("Research profile loaded: %d interests, %d keywords",
                len(profile.interests), len(profile.keywords))

    # 3. Inject research profile into ContextBuilder
    memory_store = _register_research_memory(gateway, workspace)
    if hasattr(gateway, "agent_loop") and gateway.agent_loop is not None:
        context_builder = gateway.agent_loop.context_builder
        # Store profile reference on the context builder for injection
        context_builder.research_profile = profile  # type: ignore[attr-defined]
        context_builder.research_memory_store = memory_store  # type: ignore[attr-defined]
        _register_conversation_memory(
            gateway.agent_loop,
            profile=profile,
            memory_store=memory_store,
            config=config,
        )

    # 4. Create paper store and register paper tools
    _register_paper_tools(gateway, workspace, config)

    # 5. Register watcher tools (sources, dedup, scorer, digest)
    _register_watcher(gateway, workspace, profile, config)

    # 6. Register workflow tools and stores
    _register_workflows(gateway, workspace)

    # 7. Persist background delivery/attempt state and resume interrupted runs
    _register_background_recovery(gateway, workspace, config)

    # 8. Register HTTP routes for research APIs
    _register_research_routes(gateway)

    # 9. Register research commands on the command router
    _register_research_commands(gateway)

    logger.info("Research runtime mounted successfully")


# ---------------------------------------------------------------------------
# HTTP route registration
# ---------------------------------------------------------------------------


def _register_research_memory(gateway: Any, workspace: Path) -> Any:
    """Create layered research memory stores and register memory tools."""
    try:
        from ggbot.research.memory import ResearchMemoryStore
        from ggbot.research.memory_tools import create_research_memory_tools

        store = ResearchMemoryStore(workspace)
        gateway._research_memory_store = store  # type: ignore[attr-defined]
        if hasattr(gateway, "agent_loop") and gateway.agent_loop is not None:
            gateway.agent_loop.tool_registry.register_many(create_research_memory_tools(store))
            logger.info("Registered research memory tools")
        return store
    except Exception:
        logger.exception("Failed to register research memory tools")
        return None


def _register_conversation_memory(
    agent_loop: Any,
    *,
    profile: Any,
    memory_store: Any,
    config: Any,
) -> None:
    """Attach best-effort post-turn research reflection to ordinary sessions."""
    research = getattr(config, "research", None)
    if (
        memory_store is None
        or research is None
        or not bool(getattr(research, "conversation_memory_enabled", True))
    ):
        agent_loop.conversation_memory_sedimenter = None
        return
    try:
        from ggbot.research.conversation_memory import (
            ConversationResearchMemorySedimenter,
        )

        agent_loop.conversation_memory_sedimenter = ConversationResearchMemorySedimenter(
            provider=agent_loop.provider,
            memory_store=memory_store,
            profile=profile,
            model=getattr(research, "conversation_memory_model", None),
            recent_messages=getattr(research, "conversation_memory_recent_messages", 12),
            max_source_chars=getattr(research, "conversation_memory_max_source_chars", 16000),
            max_items=getattr(research, "conversation_memory_max_items", 6),
            min_source_chars=getattr(research, "conversation_memory_min_source_chars", 80),
        )
        logger.info("Registered ordinary-conversation research memory reflection")
    except Exception:
        agent_loop.conversation_memory_sedimenter = None
        logger.exception("Failed to register conversation research memory reflection")


async def _notify_paper_batch_completion(gateway: Any, job: dict[str, Any]) -> bool:
    """Return a durable, compact batch summary to the originating session."""
    from ggbot.research.papers.batch import format_batch_completion_message

    origin = job.get("origin", {})
    if origin.get("notify_on_completion") is False:
        return False
    session_key = str(origin.get("session_key", "") or "")
    notify_session = getattr(gateway, "notify_session", None)
    if not session_key or not callable(notify_session):
        return False
    batch_id = str(job.get("batch_id", "") or "")
    return bool(await notify_session(
        session_key,
        format_batch_completion_message(
            job,
            language="zh" if _session_uses_chinese(gateway, session_key) else "en",
        ),
        channel_name=str(origin.get("channel", "") or ""),
        event_id=f"paper_batch:{batch_id}:completed",
        metadata=_paper_batch_notification_metadata(job),
    ))


def _paper_batch_notification_metadata(job: dict[str, Any]) -> dict[str, Any]:
    """Build a compact structured payload for collapsed WebUI process details."""
    summary = job.get("summary", {})
    detail_items: list[dict[str, str]] = []
    for item in job.get("items", []):
        status = str(item.get("status", "") or "")
        if status not in {"duplicate", "failed"}:
            continue
        detail_items.append({
            "status": status,
            "source": str(
                item.get("source_filename")
                or item.get("source_url")
                or item.get("source_path")
                or item.get("item_id")
                or "unknown source"
            ),
            "title": str(item.get("title", "") or ""),
            "reason": str(
                item.get("duplicate_reason")
                or item.get("error")
                or "unknown"
            )[:300],
        })
        if len(detail_items) >= 5:
            break
    return {
        "background_event": "paper_batch_completed",
        "presentation": "collapsed_process_detail",
        "batch_id": str(job.get("batch_id", "") or ""),
        "batch_status": str(job.get("status", "") or ""),
        "batch_summary": {
            "total": int(summary.get("total", 0) or 0),
            "imported": int(summary.get("imported", 0) or 0),
            "duplicates": int(summary.get("duplicates", 0) or 0),
            "failed": int(summary.get("failed", 0) or 0),
        },
        "batch_items": detail_items,
    }


def _session_uses_chinese(gateway: Any, session_key: str) -> bool:
    agent_loop = getattr(gateway, "agent_loop", None)
    session_manager = getattr(agent_loop, "session_manager", None)
    session = session_manager.get(session_key) if session_manager is not None else None
    if session is None:
        return False
    for message in reversed(getattr(session, "messages", [])):
        role = getattr(message, "role", "")
        role_value = role.value if hasattr(role, "value") else str(role)
        if role_value != "user":
            continue
        return any("\u3400" <= char <= "\u9fff" for char in message.content)
    return False


def _register_paper_tools(gateway: Any, workspace: Path, config: Any) -> None:
    """Create paper store and register paper tools into ToolRegistry."""
    try:
        from ggbot.research.papers.batch import PaperBatchIngestService
        from ggbot.research.papers.ingest import PaperMetadataEnricher
        from ggbot.research.papers.store import PaperStore
        from ggbot.research.papers.tools import create_paper_tools
        from ggbot.research.rag.client import RAGClient

        # Create paper store
        paper_store = PaperStore(workspace)
        gateway._paper_store = paper_store  # type: ignore[attr-defined]

        # Create embedded local RAG client.
        rag_client = RAGClient(gateway)
        gateway._rag_client = rag_client  # type: ignore[attr-defined]
        memory = getattr(gateway, "_research_memory_store", None)
        if memory is not None:
            memory.papers = paper_store
            memory.rag_store = rag_client.store

        metadata_enricher = None
        research = getattr(config, "research", None)
        if getattr(research, "metadata_model_enabled", True):
            provider = getattr(getattr(gateway, "agent_loop", None), "provider", None)
            if provider is not None:
                metadata_enricher = PaperMetadataEnricher(
                    provider,
                    model=getattr(research, "metadata_model", None),
                    max_preview_chars=max(1000, int(getattr(research, "metadata_preview_chars", 4000) or 4000)),
                    pdf_parse_enabled=bool(getattr(research, "pdf_parse_model_enabled", False)),
                    max_pdf_parse_chars=max(1000, int(getattr(research, "pdf_parse_max_chars", 60000) or 60000)),
                )
        gateway._paper_metadata_enricher = metadata_enricher  # type: ignore[attr-defined]
        batch_service = PaperBatchIngestService(
            workspace=workspace,
            paper_store=paper_store,
            rag_client=rag_client,
            memory_store=getattr(gateway, "_research_memory_store", None),
            metadata_enricher=metadata_enricher,
            completion_callback=lambda job: _notify_paper_batch_completion(
                gateway,
                job,
            ),
            prepare_concurrency=getattr(research, "paper_batch_prepare_concurrency", 4),
            metadata_concurrency=getattr(research, "paper_batch_metadata_concurrency", 1),
            index_concurrency=getattr(research, "paper_batch_index_concurrency", 1),
        )
        gateway._paper_batch_ingest_service = batch_service  # type: ignore[attr-defined]

        # Register paper tools
        tools = create_paper_tools(
            paper_store,
            rag_client,
            getattr(gateway, "_research_memory_store", None),
            metadata_enricher,
            batch_service,
        )
        gateway.agent_loop.tool_registry.register_many(tools)
        logger.info("Registered %d paper tool(s)", len(tools))
    except Exception:
        logger.exception("Failed to register paper tools")


def _register_watcher(gateway: Any, workspace: Path, profile: Any, config: Any) -> None:
    """Create watcher components and register watcher tools."""
    try:
        from ggbot.research.watcher.sources import create_default_sources
        from ggbot.research.watcher.dedup import WatcherDedup
        from ggbot.research.watcher.scorer import RelevanceScorer
        from ggbot.research.watcher.digest import DigestGenerator
        from ggbot.research.watcher.store import WatcherStore
        from ggbot.research.watcher.tools import create_watcher_tools
        from ggbot.research.watcher.management_tools import create_management_tools
        from ggbot.research.watcher.workspace import WatcherWorkspace

        # Create watcher components
        sources = create_default_sources(profile)
        dedup = WatcherDedup(workspace)
        scorer = RelevanceScorer(profile)
        digest_gen = DigestGenerator(workspace)
        watcher_store = WatcherStore(
            workspace, paper_store=getattr(gateway, "_paper_store", None),
            rag_client=getattr(gateway, "_rag_client", None),
            metadata_enricher=getattr(gateway, "_paper_metadata_enricher", None),
            memory_store=getattr(gateway, "_research_memory_store", None),
        )
        research = getattr(config, "research", None)
        watcher_workspace = WatcherWorkspace(
            workspace,
            cron_manager=getattr(gateway, "cron_manager", None),
            paper_store=getattr(gateway, "_paper_store", None),
            session_store=getattr(gateway.agent_loop.session_manager, "store", None),
            memory_store=getattr(gateway, "_research_memory_store", None),
            default_timezone=getattr(research, "timezone", "local"),
        )

        # Cache on gateway for API access
        gateway._watcher_store = watcher_store  # type: ignore[attr-defined]
        gateway._watcher_sources = sources  # type: ignore[attr-defined]
        gateway._watcher_workspace = watcher_workspace  # type: ignore[attr-defined]

        # Register watcher tools
        tools = [
            *create_watcher_tools(sources, watcher_store, dedup, scorer, digest_gen),
            *create_management_tools(watcher_workspace),
        ]
        gateway.agent_loop.tool_registry.register_many(tools)
        logger.info("Registered %d watcher tool(s) from %d source(s)", len(tools), len(sources))

        # Watcher remains manual until the user defines concrete constraints.
        _remove_default_watcher_cron(gateway)
    except Exception:
        logger.exception("Failed to register watcher tools")


def _register_workflows(gateway: Any, workspace: Path) -> None:
    """Create workflow components and register workflow tools."""
    try:
        from ggbot.research.workflows import (
            DeepResearchAgentTeam,
            DeepResearchService,
            DeepResearchWorkspace,
            create_deepresearch_tools,
        )

        workflow_workspace = DeepResearchWorkspace(
            workspace,
            memory_store=getattr(gateway, "_research_memory_store", None),
            rag_client=getattr(gateway, "_rag_client", None),
            verification_provider=getattr(getattr(gateway, "agent_loop", None), "provider", None),
        )
        agent_team = None
        agent_loop = getattr(gateway, "agent_loop", None)
        if agent_loop is not None:
            provider = getattr(agent_loop, "provider", None)
            tool_registry = getattr(agent_loop, "tool_registry", None)
            if provider is not None and tool_registry is not None:
                agent_team = DeepResearchAgentTeam(
                    workspace=workflow_workspace,
                    provider=provider,
                    base_registry=tool_registry,
                    workspace_path=workspace,
                )
        workflow_service = DeepResearchService(
            workflow_workspace,
            publisher=getattr(gateway, "publish", None),
            agent_team=agent_team,
        )
        gateway._workflow_workspace = workflow_workspace  # type: ignore[attr-defined]
        gateway._deepresearch_agent_team = agent_team  # type: ignore[attr-defined]
        gateway._deepresearch_service = workflow_service  # type: ignore[attr-defined]
        tools = create_deepresearch_tools(workflow_workspace, service=workflow_service)
        gateway.agent_loop.tool_registry.register_many(tools)
        logger.info("Registered %d workflow tool(s)", len(tools))
    except Exception:
        logger.exception("Failed to register workflow tools")


def _register_background_recovery(gateway: Any, workspace: Path, config: Any) -> None:
    """Attach durable lifecycle callbacks shared by Watcher and Deep Research."""
    try:
        from ggbot.research.background_runs import DurableBackgroundRunManager

        research = getattr(config, "research", None)
        manager = DurableBackgroundRunManager(
            workspace,
            watcher_workspace=getattr(gateway, "_watcher_workspace", None),
            workflow_workspace=getattr(gateway, "_workflow_workspace", None),
            max_attempts=getattr(research, "background_max_attempts", 3),
            retry_base_seconds=getattr(
                research,
                "background_retry_base_seconds",
                15.0,
            ),
            retry_max_seconds=getattr(
                research,
                "background_retry_max_seconds",
                300.0,
            ),
        )
        gateway._background_run_manager = manager  # type: ignore[attr-defined]
        agent_loop = getattr(gateway, "agent_loop", None)
        if agent_loop is not None:
            agent_loop.register_callbacks(
                on_run_started=manager.on_run_started,
                on_run_finished=manager.on_run_finished,
                execution_policy=manager.execution_policy,
            )
        logger.info("Registered durable research background recovery")
    except Exception:
        logger.exception("Failed to register durable research background recovery")


def _remove_default_watcher_cron(gateway: Any) -> None:
    """Remove the old unconstrained default watcher cron job if present."""
    try:
        cron_manager = getattr(gateway, "cron_manager", None)
        if cron_manager is None:
            return
        removed = 0
        for job in list(cron_manager.list_jobs()):
            if (
                job.chat_id == "research"
                and job.channel == "webui"
                and job.text == "Run watcher_fetch to check for new research papers"
            ):
                if cron_manager.remove_job(job.job_id):
                    removed += 1
        if removed:
            logger.info("Removed %d unconstrained default watcher cron job(s)", removed)
    except Exception:
        logger.debug("Failed to remove default watcher cron job (non-critical)")


def _register_research_routes(gateway: Any) -> None:
    """Register research API routes on available HTTP channels.

    Currently registers:
    - GET /api/research/papers — list papers
    - POST /api/research/papers/ingest — ingest a paper
    - GET /api/research/search — search papers
    - GET /api/research/watcher/items — watcher items
    - GET /api/research/workflows — list workflows
    """
    try:
        from ggbot.research.api import register_routes
        register_routes(gateway)
    except ImportError:
        logger.debug("Research API routes not yet implemented; skipping")


# ---------------------------------------------------------------------------
# Command registration
# ---------------------------------------------------------------------------


def _register_research_commands(gateway: Any) -> None:
    """Register research-related slash commands.

    Placeholder — commands like ``/paper search``, ``/watcher status``
    and ``/workflow list`` will be registered here as the corresponding
    tools become available.
    """
    # Will be implemented as paper/watcher/workflow tools mature
    pass
