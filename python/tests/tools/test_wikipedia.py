# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import asyncio
import time

import pytest

pytest.importorskip("wikipediaapi", reason="Optional module [wikipedia] not installed.")

from beeai_framework.tools import ToolInputValidationError
from beeai_framework.tools.search.wikipedia import (
    WikipediaTool,
    WikipediaToolInput,
    WikipediaToolOutput,
)

"""
Utility functions and classes
"""

"""
E2E Tests
"""


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_call_invalid_input_type() -> None:
    tool = WikipediaTool()
    with pytest.raises(ToolInputValidationError):
        await tool.run(input={"search": "Bee"})


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_output() -> None:
    tool = WikipediaTool()
    result = await tool.run(input=WikipediaToolInput(query="bee"))
    assert type(result) is WikipediaToolOutput
    assert "Bees are winged" in result.get_text_content()


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_full_text_output() -> None:
    tool = WikipediaTool()
    result = await tool.run(input=WikipediaToolInput(query="bee", full_text=True))
    assert type(result) is WikipediaToolOutput
    assert "n-triscosane" in result.get_text_content()


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_alternate_language() -> None:
    tool = WikipediaTool(language="fr")
    result = await tool.run(input=WikipediaToolInput(query="bee"))
    assert isinstance(result, WikipediaToolOutput)
    print(result.get_text_content())
    assert "Les abeilles (Anthophila) forment un clade d'insectes" in result.get_text_content()


class _SlowPage:
    title = "Bee"
    summary = "Bees are winged insects."
    text = summary
    fullurl = "https://en.wikipedia.org/wiki/Bee"
    langlinks: dict[str, "_SlowPage"] = {}  # noqa: RUF012

    def exists(self) -> bool:
        return True


class _SlowClient:
    def page(self, title: str) -> _SlowPage:
        time.sleep(0.5)  # a blocking HTTP request, like wikipediaapi's
        return _SlowPage()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_does_not_block_event_loop() -> None:
    tool = WikipediaTool()
    # pyrefly: ignore [bad-assignment]
    tool.client = _SlowClient()

    task = asyncio.ensure_future(tool.run(input=WikipediaToolInput(query="bee")))
    start = time.perf_counter()
    await asyncio.sleep(0.05)
    stalled = time.perf_counter() - start

    result = await task
    assert "Bees are winged" in result.get_text_content()
    assert stalled < 0.3
