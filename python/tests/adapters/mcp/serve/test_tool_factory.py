# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import importlib
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

pytest.importorskip("mcp", reason="Optional module [mcp] not installed.")
from mcp.types import CallToolResult, TextContent
from pydantic import BaseModel

from beeai_framework.adapters.mcp.serve.server import MCPNativeTool, _tool_factory
from beeai_framework.context import RunContext
from beeai_framework.emitter import Emitter
from beeai_framework.tools import ToolError
from beeai_framework.tools.mcp.utils.compat import MCP_V2, get_field
from beeai_framework.tools.tool import Tool
from beeai_framework.tools.types import StringToolOutput, ToolRunOptions
from beeai_framework.utils.strings import to_safe_word


async def run_tool(mcp_tool: MCPNativeTool, arguments: dict[str, Any]) -> Any:
    run: Callable[..., Awaitable[Any]] = mcp_tool.run
    if MCP_V2:  # mcp 2.x requires a request context
        return await run(arguments, importlib.import_module("mcp.server.mcpserver").Context())
    return await run(arguments)


class DummyInput(BaseModel):
    value: str = ""


class SuccessTool(Tool[DummyInput, ToolRunOptions, StringToolOutput]):
    name = "success_tool"
    description = "Returns a string"
    input_schema = DummyInput

    def _create_emitter(self) -> Emitter:
        return Emitter.root().child(namespace=["tool", "custom", to_safe_word(self.name)], creator=self)

    async def _run(self, input: DummyInput, options: Any, context: RunContext) -> StringToolOutput:
        return StringToolOutput("ok")


class FailingTool(Tool[DummyInput, ToolRunOptions, StringToolOutput]):
    name = "failing_tool"
    description = "Always fails"
    input_schema = DummyInput

    def _create_emitter(self) -> Emitter:
        return Emitter.root().child(namespace=["tool", "custom", to_safe_word(self.name)], creator=self)

    async def _run(self, input: DummyInput, options: Any, context: RunContext) -> StringToolOutput:
        raise ToolError("something went wrong", context={"request_id": "abc-123"})


class FailingToolNoContext(Tool[DummyInput, ToolRunOptions, StringToolOutput]):
    name = "failing_tool_no_ctx"
    description = "Fails without context"
    input_schema = DummyInput

    def _create_emitter(self) -> Emitter:
        return Emitter.root().child(namespace=["tool", "custom", to_safe_word(self.name)], creator=self)

    async def _run(self, input: DummyInput, options: Any, context: RunContext) -> StringToolOutput:
        raise RuntimeError("unexpected failure")


class FailingToolWithCause(FailingToolNoContext):
    name = "failing_tool_with_cause"

    async def _run(self, input: DummyInput, options: Any, context: RunContext) -> StringToolOutput:
        raise ToolError("lookup failed", cause=RuntimeError("password=secret"))


class FailingToolWithoutMessage(FailingToolNoContext):
    name = "failing_tool_without_message"

    async def _run(self, input: DummyInput, options: Any, context: RunContext) -> StringToolOutput:
        raise NotImplementedError


class TestToolFactory:
    @pytest.mark.asyncio
    @pytest.mark.unit
    async def test_success_returns_result_with_meta(self) -> None:
        mcp_tool = _tool_factory(SuccessTool())
        result = await run_tool(mcp_tool, {"value": "test"})

        assert isinstance(result, CallToolResult)
        assert not get_field(result, "is_error")
        assert result.meta == {"is_empty": False}
        assert len(result.content) == 1
        assert isinstance(result.content[0], TextContent)
        assert result.content[0].text == "ok"

    @pytest.mark.asyncio
    @pytest.mark.unit
    async def test_error_returns_error_result_with_context_in_meta(self) -> None:
        mcp_tool = _tool_factory(FailingTool())
        result = await run_tool(mcp_tool, {"value": "test"})

        assert isinstance(result, CallToolResult)
        assert get_field(result, "is_error")
        assert isinstance(result.content[0], TextContent)
        assert "something went wrong" in result.content[0].text
        assert result.meta is not None
        assert result.meta["error_context"]["request_id"] == "abc-123"

    @pytest.mark.asyncio
    @pytest.mark.unit
    async def test_error_without_explicit_context_still_has_tool_name(self) -> None:
        mcp_tool = _tool_factory(FailingToolNoContext())
        result = await run_tool(mcp_tool, {"value": "test"})

        assert isinstance(result, CallToolResult)
        assert get_field(result, "is_error")
        # ToolError.ensure() always adds the tool name to context
        assert result.meta == {"error_context": {"name": "failing_tool_no_ctx"}}

    @pytest.mark.asyncio
    @pytest.mark.unit
    async def test_error_message_includes_tool_name(self) -> None:
        mcp_tool = _tool_factory(FailingTool())
        result = await run_tool(mcp_tool, {"value": "test"})

        assert isinstance(result.content[0], TextContent)
        assert result.content[0].text.startswith("Error executing tool failing_tool: ")

    @pytest.mark.asyncio
    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("tool", "reason"),
        [
            (FailingToolNoContext(), "unexpected failure"),
            (FailingToolWithoutMessage(), "NotImplementedError"),
            # The cause of an error the tool raised itself is not sent to the client.
            (FailingToolWithCause(), "lookup failed"),
        ],
    )
    async def test_error_message_includes_reason(self, tool: FailingToolNoContext, reason: str) -> None:
        result = await run_tool(_tool_factory(tool), {"value": "test"})

        assert get_field(result, "is_error")
        assert result.content[0].text == f"Error executing tool {tool.name}: {reason}"

    @pytest.mark.unit
    def test_convert_result_passes_through_error_results(self) -> None:
        mcp_tool = _tool_factory(SuccessTool())
        convert_result = mcp_tool.fn_metadata.convert_result

        error_result = CallToolResult(
            content=[TextContent(type="text", text="error")],
            isError=True,
            _meta={"error_context": {"key": "val"}},
        )
        converted = convert_result(error_result)

        assert isinstance(converted, CallToolResult)
        assert get_field(converted, "is_error")
        assert converted.meta == {"error_context": {"key": "val"}}

    @pytest.mark.unit
    def test_convert_result_for_success(self) -> None:
        mcp_tool = _tool_factory(SuccessTool())
        convert_result = mcp_tool.fn_metadata.convert_result

        success_result = CallToolResult(
            content=[TextContent(type="text", text="ok")],
            isError=False,
            _meta={"is_empty": False},
        )
        converted = convert_result(success_result)

        if MCP_V2:  # the result is passed through as is
            assert converted is success_result
            return

        assert isinstance(converted, tuple)
        assert len(converted) == 2
        content, structured = converted
        assert content == success_result.content
        assert structured == get_field(success_result, "structured_content")
