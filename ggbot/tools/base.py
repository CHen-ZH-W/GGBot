"""Tool base class and execution context."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ggbot.bus.events import ToolResult


@dataclass(frozen=True)
class ToolContext:
    """Execution context passed to every tool call."""

    workspace: Path
    channel: str = ""
    session_key: str = ""
    user_id: str | None = None
    mutation_scope: str = "unrestricted"


class Tool(ABC):
    """Abstract base class for all tools.

    Implementors must provide ``name``, ``description``, ``parameters``
    and ``execute``.  The registry uses the metadata properties to
    decide scheduling (exclusive / concurrent) and safety policies
    (read-only checks).
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique tool name (used in function-calling)."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable description for the LLM."""

    @property
    @abstractmethod
    def parameters(self) -> dict[str, Any]:
        """JSON-Schema object describing the accepted arguments."""

    @property
    def read_only(self) -> bool:
        """If True the tool does **not** mutate external state.

        Used by safety policies to decide whether the tool is allowed
        in read-only channels (e.g. a public API endpoint).
        """
        return False

    @property
    def exclusive(self) -> bool:
        """If True the tool must run serially, not concurrently with others."""
        return False

    @property
    def concurrency_safe(self) -> bool:
        """If True the tool can safely run concurrently with other calls.

        This is the logical negation of *exclusive* and exists only for
        explicit documentation.
        """
        return not self.exclusive

    @abstractmethod
    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """Execute the tool and return a ``ToolResult``."""

    def get_schema(self) -> dict[str, Any]:
        """Return the OpenAI-compatible function schema."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }
