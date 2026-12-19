"""Tool base class and execution context."""

from __future__ import annotations

import asyncio
import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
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
    should_stop: Callable[[], bool] | None = None
    stop_event: asyncio.Event | None = None
    request_text: str = ""  # Original inbound message, independent of tool arguments.
    citations: list[dict[str, str]] = field(default_factory=list, compare=False, repr=False)
    managed_run: bool = False

    def cite(self, *, title: str, excerpt: str, url: str = "", location: str = "",
             paper_id: str = "", chunk_id: str = "") -> int:
        """Assign a stable number to a source observed by a tool in this turn."""
        source = dict(title=title, excerpt=excerpt.strip()[:800], url=url, location=location,
                      paper_id=paper_id, chunk_id=chunk_id)
        if source in self.citations:
            return self.citations.index(source) + 1
        self.citations.append(source)
        return len(self.citations)

    def citation_metadata(self, content: str) -> dict[str, Any]:
        if not self.citations:
            return {}
        numbers = {value.strip() for group in re.findall(r"\[([0-9]+(?:,\s*[0-9]+)*)\]", content)
                   for value in group.split(",")}
        cited = {str(i): source for i, source in enumerate(self.citations, 1) if str(i) in numbers}
        return {"citations": cited} if cited else {}


class Tool(ABC):
    """Abstract base class for all tools.

    Implementors must provide ``name``, ``description``, ``parameters``
    and ``execute``.  The registry uses the metadata properties to
    decide scheduling (exclusive / concurrent) and safety policies
    (read-only checks).
    """

    # Workflow bookkeeping requires a verified managed-run policy.
    background_only = False
    managed_description: str | None = None
    # External servers own their input schemas, including open extension fields.
    external_schema = False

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

    def parameters_for(self, *, managed: bool) -> dict[str, Any]:
        """Narrow the argument contract for managed jobs when necessary."""
        return self.parameters

    def get_schema(self, *, managed: bool = False) -> dict[str, Any]:
        """Return the OpenAI-compatible function schema."""
        parameters = deepcopy(self.parameters_for(managed=managed))
        if not self.external_schema:
            _close_declared_objects(parameters)
        description = self.managed_description if managed and self.managed_description else self.description
        return {"name": self.name, "description": description, "parameters": parameters}


def _close_declared_objects(schema: dict[str, Any]) -> None:
    """Reject unknown fields in fixed shapes. Keep free-form metadata open."""
    properties = schema.get("properties")
    if schema.get("type") == "object" and isinstance(properties, dict):
        schema.setdefault("additionalProperties", False)
        for field_schema in properties.values():
            if isinstance(field_schema, dict):
                _close_declared_objects(field_schema)
    items = schema.get("items")
    if isinstance(items, dict):
        _close_declared_objects(items)
