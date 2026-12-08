# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import asyncio
import os

try:
    from ddgs import DDGS
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "Optional module [duckduckgo] not found.\nRun 'pip install \"beeai-framework[duckduckgo]\"' to install."
    ) from e

from typing import Any, Self

from pydantic import BaseModel, Field

from beeai_framework.context import RunContext
from beeai_framework.emitter.emitter import Emitter
from beeai_framework.logger import Logger
from beeai_framework.tools import ToolError
from beeai_framework.tools.search import SearchToolOutput, SearchToolResult
from beeai_framework.tools.tool import Tool
from beeai_framework.tools.types import ToolRunOptions

logger = Logger(__name__)


class DuckDuckGoSearchType:
    STRICT = "STRICT"
    MODERATE = "MODERATE"
    OFF = "OFF"


class DuckDuckGoSearchToolInput(BaseModel):
    query: str = Field(description="The search query.")


class DuckDuckGoSearchToolResult(SearchToolResult):
    pass


class DuckDuckGoSearchToolOutput(SearchToolOutput):
    pass


class DuckDuckGoSearchTool(Tool[DuckDuckGoSearchToolInput, ToolRunOptions, DuckDuckGoSearchToolOutput]):
    name = "DuckDuckGo"
    description = "Search for online trends, news, current events, real-time information, or research topics."
    input_schema = DuckDuckGoSearchToolInput

    def __init__(
        self,
        max_results: int = 10,
        safe_search: str = DuckDuckGoSearchType.STRICT,
        *,
        options: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(options)
        self.max_results = max_results
        self.safe_search = safe_search
        self.backend = "duckduckgo"

    def _create_emitter(self) -> Emitter:
        return Emitter.root().child(
            namespace=["tool", "search", self.backend],
            creator=self,
        )

    async def _run(
        self, input: DuckDuckGoSearchToolInput, options: ToolRunOptions | None, context: RunContext
    ) -> DuckDuckGoSearchToolOutput:
        try:
            ddgs = DDGS(
                proxy=os.environ.get("BEEAI_DDG_TOOL_PROXY"),
                verify=os.environ.get("BEEAI_DDG_TOOL_PROXY_VERIFY", "").lower() != "false",
            )
            # DDGS makes blocking HTTP requests; run them in a thread so they don't stall the event loop.
            results = await asyncio.to_thread(
                ddgs.text, input.query, max_results=self.max_results, safesearch=self.safe_search, backend=self.backend
            )
            search_results: list[SearchToolResult] = [
                DuckDuckGoSearchToolResult(
                    title=result.get("title") or "", description=result.get("body") or "", url=result.get("href") or ""
                )
                for result in results
            ]
            return DuckDuckGoSearchToolOutput(search_results)

        except Exception as e:
            raise ToolError("Error performing search:") from e

    async def clone(self) -> Self:
        tool = self.__class__(
            max_results=self.max_results,
            safe_search=self.safe_search,
            options=self.options,
        )
        tool.name = self.name
        tool.description = self.description
        tool.backend = self.backend
        tool.middlewares.extend(self.middlewares)
        tool._cache = await self.cache.clone()
        return tool
