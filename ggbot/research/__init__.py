"""ggbot research assistant runtime extension package.

This package extends the local ggbot runtime with research-oriented
capabilities: paper library RAG tools, research watcher, multi-agent
workflows, and layered research memory.

All capabilities are mounted onto the existing runtime modules
(ToolRegistry, ContextBuilder, SessionManager, Cron/Heartbeat, etc.)
rather than running as a standalone service.
"""

from ggbot.research.runtime import register_research_runtime

__all__ = ["register_research_runtime"]
