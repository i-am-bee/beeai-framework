# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import AsyncMock, patch

import pytest

from beeai_framework.tools import AnyTool, ToolRunOptions
from beeai_framework.tools.code.sandbox import SandboxTool, SandboxToolCreateError, SandboxToolOptions


@pytest.mark.asyncio
async def test_sandbox_error_messages_joined_correctly() -> None:
    error_messages = ["SyntaxError on line 1", "Missing return statement"]

    with (
        patch(
            "beeai_framework.tools.code.sandbox.PythonTool.call_code_interpreter",
            new_callable=AsyncMock,
            return_value={"error_messages": error_messages},
        ),
        pytest.raises(SandboxToolCreateError) as exc_info,
    ):
        await SandboxTool.from_source_code(
            url="http://fake-url",
            source_code="def broken(): pass",
        )

    assert "SyntaxError on line 1\nMissing return statement" in str(exc_info.value)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("url", ["http://fake-url", "http://fake-url/"])
async def test_sandbox_urls_ignore_trailing_slash(url: str) -> None:
    with patch(
        "beeai_framework.tools.code.sandbox.PythonTool.call_code_interpreter",
        new_callable=AsyncMock,
        return_value={
            "tool_name": "test",
            "tool_description": "A test tool",
            "tool_input_schema_json": '{"type": "object", "properties": {}}',
        },
    ) as call_code_interpreter:
        tool = await SandboxTool.from_source_code(url=url, source_code="def test() -> None: ...")
    assert call_code_interpreter.call_args.args[0] == "http://fake-url/v1/parse-custom-tool"

    with patch(
        "beeai_framework.tools.code.sandbox.PythonTool.call_code_interpreter",
        new_callable=AsyncMock,
        return_value={"tool_output_json": "null"},
    ) as call_code_interpreter:
        await tool.run({})
    assert call_code_interpreter.call_args.args[0] == "http://fake-url/v1/execute-custom-tool"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_sandbox_accepts_plain_run_options() -> None:
    tool: AnyTool = SandboxTool(
        SandboxToolOptions(
            code_interpreter_url="http://fake-url",
            source_code="def test() -> None: ...",
            name="test",
            description="A test tool",
            input_schema={"type": "object", "properties": {}},
            env={"MY_ENV": "MY_VALUE"},
        )
    )

    with patch(
        "beeai_framework.tools.code.sandbox.PythonTool.call_code_interpreter",
        new_callable=AsyncMock,
        return_value={"tool_output_json": "null"},
    ) as call_code_interpreter:
        await tool.run({}, ToolRunOptions(timeout=30))
    assert call_code_interpreter.call_args.args[1]["env"] == {"MY_ENV": "MY_VALUE"}
