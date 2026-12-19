"""Tool registry — holds, validates and executes tools."""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Sequence
from contextlib import asynccontextmanager
from typing import Any

import jsonschema
from jsonschema import ValidationError

from ggbot.bus.events import ToolCall, ToolResult
from ggbot.config import ToolConfig
from ggbot.tools.base import Tool, ToolContext

logger = logging.getLogger(__name__)


class _ExecutionGate:
    """Share readers, but isolate mutations across sessions and scoped views."""

    def __init__(self) -> None:
        self.condition = asyncio.Condition()
        self.readers = 0
        self.writer = False
        self.waiting_writers = 0

    @asynccontextmanager
    async def hold(self, exclusive: bool):
        async with self.condition:
            if exclusive:
                self.waiting_writers += 1
                try:
                    await self.condition.wait_for(lambda: not self.writer and not self.readers)
                    self.writer = True
                finally:
                    self.waiting_writers -= 1
                    self.condition.notify_all()
            else:
                await self.condition.wait_for(lambda: not self.writer and not self.waiting_writers)
                self.readers += 1
        try:
            yield
        finally:
            async with self.condition:
                if exclusive:
                    self.writer = False
                else:
                    self.readers -= 1
                self.condition.notify_all()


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
                number = float(value)
                return number if math.isfinite(number) else value
            except ValueError:
                pass

    return value


def _coerce_arguments(arguments: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    """Walk the schema and coerce argument types."""
    properties = schema.get("properties", {})
    coerced: dict[str, Any] = {}
    for key, value in arguments.items():
        field = properties.get(key)
        if not isinstance(field, dict):
            coerced[key] = value
            continue
        if isinstance(value, dict) and "properties" in field:
            value = _coerce_arguments(value, field)
        elif isinstance(value, list) and isinstance(field.get("items"), dict):
            item = field["items"]
            value = [
                _coerce_arguments(entry, item) if isinstance(entry, dict) and "properties" in item
                else _coerce_argument(entry, item.get("type"))
                for entry in value
            ]
        coerced[key] = _coerce_argument(value, field.get("type"))
    return coerced


class ToolRegistry:
    """Central registry for all agent tools.

    Responsibilities:
    - Register / unregister tools
    - Return JSON schemas for LLM function-calling (sorted by name)
    - Validate incoming tool-call arguments (JSON Schema + type coercion)
    - Execute tool calls, respecting *exclusive* serialisation
    """

    def __init__(self, config: ToolConfig | None = None, *, bindings: dict[str, str] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        self.config = config or ToolConfig()
        self._execution_gate = _ExecutionGate()
        self._managed = False
        self._bindings = dict(bindings or {})

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, tool: Tool) -> None:
        """Add a tool to the registry."""
        self.register_many([tool])
        logger.debug("Registered tool %r", tool.name)

    def register_many(self, tools: Sequence[Tool]) -> None:
        pending = dict(self._tools)
        for tool in tools:
            if not tool.name.strip() or (tool.name in pending and pending[tool.name] is not tool):
                raise ValueError(f"Invalid or duplicate tool name: {tool.name!r}")
            pending[tool.name] = tool
        self._tools = pending

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def list_tools(self) -> list[str]:
        return sorted(self._tools.keys())

    def get_tool(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def scoped(
        self, names: set[str], *, managed: bool = False, bindings: dict[str, str] | None = None,
    ) -> ToolRegistry:
        """Return a registry view containing only the requested tool names."""
        constraints = dict(self._bindings)
        for key, value in (bindings or {}).items():
            if key in constraints and value != constraints[key]:
                raise ValueError(f"Cannot override bound tool parameter: {key}")
            constraints[key] = value
        scoped = ToolRegistry(self.config, bindings=constraints)
        scoped._execution_gate = self._execution_gate
        scoped._managed = self._managed or managed
        scoped._tools = {
            name: tool
            for name, tool in self._tools.items()
            if name in names
        }
        return scoped

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def _schema(self, tool: Tool) -> dict[str, Any]:
        """Use the same contract for the model, validation and execution."""
        schema = tool.get_schema(managed=self._managed)
        parameters = schema["parameters"]
        for key, value in self._bindings.items():
            if key in parameters.get("properties", {}):
                parameters["properties"][key]["const"] = value
                required = parameters.setdefault("required", [])
                if key not in required:
                    required.append(key)
        return schema

    def get_schemas(self) -> list[dict[str, Any]]:
        """Stable schema order for prompt caching. Hide internal jobs in ordinary runs."""
        return [
            self._schema(tool) for tool in sorted(self._tools.values(), key=lambda t: t.name)
            if self._managed or not tool.background_only
        ]

    def _prepare(
        self, call: ToolCall,
    ) -> tuple[Tool | None, dict[str, Any], str | None]:
        tool = self._tools.get(call.name)
        if tool is None or (tool.background_only and not self._managed):
            return None, {}, f"Tool '{call.name}' is not available."
        if not isinstance(call.arguments, dict):
            return None, {}, "Tool arguments must be a JSON object."
        try:
            schema = self._schema(tool)["parameters"]
            arguments = _coerce_arguments(call.arguments, schema)
            jsonschema.validate(instance=arguments, schema=schema)
        except ValidationError as exc:
            path = "/".join(str(p) for p in exc.path) or "root"
            return None, {}, f"Argument validation error at '{path}': {exc.message}"
        except (jsonschema.SchemaError, AttributeError, TypeError, ValueError):
            return None, {}, f"Invalid parameter schema for {tool.name}."
        return tool, arguments, None

    def validate(self, tool_call: ToolCall) -> tuple[bool, str | None]:
        """Validate against this registry's effective argument and access policy."""
        _, _, error = self._prepare(tool_call)
        return error is None, error

    async def execute(self, tool_call: ToolCall, ctx: ToolContext) -> ToolResult:
        """Only execute arguments validated for this run and this tool instance."""
        def fail(message: str) -> ToolResult:
            return ToolResult(tool_call.id, tool_call.name, message, is_error=True)

        if self._managed != ctx.managed_run:
            return fail("Tool execution context does not match the managed run policy.")
        if ctx.mutation_scope not in {"read_only", "write", "full_rebuild", "unrestricted"}:
            return fail("Invalid tool mutation scope.")
        tool, arguments, error = self._prepare(tool_call)
        if error or tool is None:
            return fail(error or "Tool is not available.")
        if ctx.mutation_scope == "read_only" and not tool.read_only:
            return fail(f"Tool '{tool.name}' requires write access in a read-only execution.")

        try:
            async with self._execution_gate.hold(tool.exclusive or not tool.read_only):
                if self._tools.get(tool_call.name) is not tool:
                    return fail(f"Tool '{tool_call.name}' is no longer available.")
                if ((ctx.should_stop is not None and ctx.should_stop())
                        or (ctx.stop_event is not None and ctx.stop_event.is_set())):
                    return fail("Tool execution cancelled by user request. No action was started.")
                result = await tool.execute(arguments, ctx)
            return ToolResult(tool_call.id, tool_call.name, result.output, is_error=result.is_error)
        except Exception as exc:
            logger.exception("Tool %s failed", tool_call.name)
            return fail(f"Tool execution error: {exc}")

    async def execute_many(
        self,
        tool_calls: list[ToolCall],
        ctx: ToolContext,
    ) -> list[ToolResult]:
        """Preserve model order across writes. Only adjacent safe reads overlap."""
        results: list[ToolResult] = []
        reads: list[ToolCall] = []

        async def flush() -> None:
            if reads:
                results.extend(await asyncio.gather(*(self.execute(call, ctx) for call in reads)))
                reads.clear()

        offered = dict(self._tools)
        for call in tool_calls:
            tool = offered.get(call.name)
            if tool is None or self.get_tool(call.name) is not tool:
                await flush()
                results.append(ToolResult(call.id, call.name,
                    f"Tool '{call.name}' is not available in this step.", is_error=True))
                continue
            if tool and tool.read_only and tool.concurrency_safe and not tool.exclusive:
                reads.append(call)
            else:
                await flush()
                results.append(await self.execute(call, ctx))
        await flush()
        return results
