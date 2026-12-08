# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import asyncio
import time
from typing import Any

import pytest

pytest.importorskip("ddgs", reason="Optional module [duckduckgo] not installed.")

from beeai_framework.tools import ToolInputValidationError
from beeai_framework.tools.search.duckduckgo import (
    DuckDuckGoSearchTool,
    DuckDuckGoSearchToolInput,
    DuckDuckGoSearchToolOutput,
)

"""
Utility functions and classes
"""


@pytest.fixture
def tool() -> DuckDuckGoSearchTool:
    tool = DuckDuckGoSearchTool()
    tool.backend = "auto"
    return tool


"""
Unit Tests
"""


class _SlowDDGS:
    def __init__(self, **kwargs: Any) -> None:
        pass

    def text(self, query: str, **kwargs: Any) -> list[dict[str, str]]:
        time.sleep(0.5)  # a blocking HTTP request, like ddgs's
        return [{"title": "BeeAI", "body": "A framework.", "href": "https://example.com"}]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_does_not_block_event_loop(tool: DuckDuckGoSearchTool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("beeai_framework.tools.search.duckduckgo.duckduckgo.DDGS", _SlowDDGS)

    task = asyncio.ensure_future(tool.run(input=DuckDuckGoSearchToolInput(query="beeai")))
    start = time.perf_counter()
    await asyncio.sleep(0.05)
    stalled = time.perf_counter() - start

    result = await task
    assert [r.title for r in result.results] == ["BeeAI"]
    assert stalled < 0.3


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_invalid_input_type(tool: DuckDuckGoSearchTool) -> None:
    with pytest.raises(ToolInputValidationError):
        await tool.run(input={"search": "Poland"})


"""
E2E Tests
"""


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_output(tool: DuckDuckGoSearchTool) -> None:
    result = await tool.run(
        input=DuckDuckGoSearchToolInput(query="What is the highest mountain of the Czech Republic?")
    )
    assert type(result) is DuckDuckGoSearchToolOutput
    assert "Sněžka" in result.get_text_content()
