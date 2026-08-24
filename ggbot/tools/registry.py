"""Tool registry — holds, validates and executes tools."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from typing import Any

import jsonschema
from jsonschema import ValidationError

from ggbot.bus.events import ToolCall, ToolResult
from ggbot.config import ToolConfig
from ggbot.tools.base import Tool, ToolContext

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Argument validation helpers
# ---------------------------------------------------------------------------


def _coerce_argument(value: Any, schema_type: str | list[str] | None) -> Any:
    """Best-effort type coercion for common JSON-Schema types."""
    if schema_type is None:
        return value
    types = schema_type if isinstance(schema_type, list) else [schema_type]

    if value is None and "null" in types:
        return None

    # If already correct type, return as-is
    if isinstance(value, bool) and "boolean" in types:
        return value
    if isinstance(value, int) and "integer" in types:
        return value
    if isinstance(value, float) and "number" in types:
        return value
    if isinstance(value, str) and "string" in types:
        return value
    if isinstance(value, list) and "array" in types:
        return value
    if isinstance(value, dict) and "object" in types:
        return value

    # Coerce from string
    if isinstance(value, str):
        if "boolean" in types:
            low = value.lower()
            if low in ("true", "1", "yes", "on"):
                return True
            if low in ("false", "0", "no", "off"):
                return False
        if "integer" in types:
            try:
                return int(value)
            except ValueError:
                pass
        if "number" in types:
            try:
                return float(value)
            except ValueError:
                pass

    return value


def _coerce_arguments(arguments: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    """Walk the schema and coerce argument types."""
    properties = schema.get("properties", {})
    coerced: dict[str, Any] = {}
    for key, value in arguments.items():
        prop_schema = properties.get(key, {})
        coerced[key] = _coerce_argument(value, prop_schema.get("type"))
    return coerced


class ToolRegistry:
    """Central registry for all agent tools.

    Responsibilities:
    - Register / unregister tools
    - Return JSON schemas for LLM function-calling (sorted by name)
    - Validate incoming tool-call arguments (JSON Schema + type coercion)
    - Execute tool calls, respecting *exclusive* serialisation
    """

    def __init__(self, config: ToolConfig | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        self.config = config or ToolConfig()

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, tool: Tool) -> None:
        """Add a tool to the registry."""
        self._tools[tool.name] = tool
        logger.debug("Registered tool %r", tool.name)

    def register_many(self, tools: Sequence[Tool]) -> None:
        for t in tools:
            self.register(t)

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def list_tools(self) -> list[str]:
        return sorted(self._tools.keys())

    def get_tool(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def scoped(self, names: set[str]) -> ToolRegistry:
        """Return a registry view containing only the requested tool names."""
        scoped = ToolRegistry(self.config)
        scoped._tools = {
            name: tool
            for name, tool in self._tools.items()
            if name in names
        }
        return scoped

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def get_schemas(self) -> list[dict[str, Any]]:
        """Return schemas for all registered tools, sorted by name.

        Stable ordering is important for prompt-cache hit rates on
        providers that cache the system prompt + tools list.
        """
        return [t.get_schema() for t in sorted(self._tools.values(), key=lambda t: t.name)]

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(
        self,
        tool_call: ToolCall,
    ) -> tuple[bool, str | None]:
        """Validate a tool call against its JSON Schema.

        Returns ``(ok, error_message)``.  When *ok* is False the
        *error_message* is human-readable and safe to send back to the
        model.
        """
        tool = self._tools.get(tool_call.name)
        if tool is None:
            return False, f"Tool '{tool_call.name}' is not available."

        schema = tool.parameters
        coerced = _coerce_arguments(tool_call.arguments, schema)

        try:
            jsonschema.validate(instance=coerced, schema=schema)
        except ValidationError as exc:
            # Produce a concise, model-friendly error
            path = "/".join(str(p) for p in exc.path) if exc.path else "root"
            return False, f"Argument validation error at '{path}': {exc.message}"

        return True, None

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    async def execute(
        self,
        tool_call: ToolCall,
        ctx: ToolContext,
    ) -> ToolResult:
        """Execute a single tool call safely."""
        tool = self._tools.get(tool_call.name)
        if tool is None:
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                output=f"Tool '{tool_call.name}' is not available.",
                is_error=True,
            )

        # Validate first
        ok, error = self.validate(tool_call)
        if not ok:
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                output=error,
                is_error=True,
            )

        if ctx.mutation_scope == "read_only" and not tool.read_only:
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                output=(
                    "Mutation blocked: the current user request is diagnostic-only. "
                    "Report the findings and ask the user for explicit repair approval "
                    "before calling a write-capable tool."
                ),
                is_error=True,
            )

        # Coerce arguments before passing to tool
        coerced = _coerce_arguments(tool_call.arguments, tool.parameters)

        try:
            result = await tool.execute(coerced, ctx)
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                output=result.output,
                is_error=result.is_error,
            )
        except Exception as exc:
            logger.exception("Tool %s failed", tool_call.name)
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                output=f"Tool execution error: {exc}",
                is_error=True,
            )

    async def execute_many(
        self,
        tool_calls: list[ToolCall],
        ctx: ToolContext,
    ) -> list[ToolResult]:
        """Execute a batch of tool calls.

        Tools marked *exclusive* are run serially; everything else runs
        concurrently.
        """
        if not tool_calls:
            return []

        # Partition into exclusive and concurrent
        exclusive: list[ToolCall] = []
        concurrent: list[ToolCall] = []
        for tc in tool_calls:
            tool = self._tools.get(tc.name)
            if tool and tool.exclusive:
                exclusive.append(tc)
            else:
                concurrent.append(tc)

        results: list[ToolResult] = []

        # Run exclusive serially
        for tc in exclusive:
            results.append(await self.execute(tc, ctx))

        # Run concurrent in parallel
        if concurrent:
            coros = [self.execute(tc, ctx) for tc in concurrent]
            results.extend(await asyncio.gather(*coros, return_exceptions=True))

        # Normalise any exceptions that leaked through
        normalised: list[ToolResult] = []
        # Map results back to original tool_calls order
        exclusive_idx = 0
        concurrent_idx = 0
        for tc in tool_calls:
            tool = self._tools.get(tc.name)
            if tool and tool.exclusive:
                res = results[exclusive_idx]
                exclusive_idx += 1
            else:
                res = results[len(exclusive) + concurrent_idx]
                concurrent_idx += 1

            if isinstance(res, BaseException):
                normalised.append(
                    ToolResult(
                        tool_call_id=tc.id,
                        name=tc.name,
                        output=f"Unhandled exception: {res}",
                        is_error=True,
                    )
                )
            else:
                normalised.append(res)

        return normalised
