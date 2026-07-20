"""Backward-compatible alias for exec_tool.

The ``shell`` tool name is deprecated in favour of ``exec``.
"""

from __future__ import annotations

from ggbot.tools.exec_tool import ExecTool

__all__ = ["ShellTool"]


class ShellTool(ExecTool):
    """Backward-compatible alias — ``name`` returns ``shell``."""

    @property
    def name(self) -> str:
        return "shell"
