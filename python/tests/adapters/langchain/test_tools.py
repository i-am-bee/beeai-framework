# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import pytest
from langchain_core.tools import StructuredTool

from beeai_framework.adapters.langchain.tools import LangChainTool
from beeai_framework.tools import AnyTool, ToolRunOptions


@pytest.mark.unit
@pytest.mark.asyncio
async def test_langchain_tool_accepts_plain_run_options() -> None:
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    tool: AnyTool = LangChainTool(StructuredTool.from_function(add))
    result = await tool.run({"a": 1, "b": 2}, ToolRunOptions(timeout=30))
    assert result.get_text_content() == "3"
