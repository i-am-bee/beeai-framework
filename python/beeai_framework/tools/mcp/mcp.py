# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0
import asyncio
import contextlib
import json
from typing import Any

from typing_extensions import TypedDict, Unpack

from beeai_framework.tools import ToolError
from beeai_framework.tools.mcp.utils.session_provider import (
    MCPClient,
    MCPClientSource,
    MCPSessionProvider,
    MCPToolCallAttempt,
    _active_tool_call,
    is_recoverable_session_error,
)

try:
    from mcp import ClientSession
    from mcp.types import (
        AudioContent,
        BlobResourceContents,
        CallToolResult,
        EmbeddedResource,
        ImageContent,
        PaginatedRequestParams,
        TextContent,
    )
    from mcp.types import Tool as MCPToolInfo

    from beeai_framework.tools.mcp.utils.compat import get_field
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "Optional module [mcp] not found.\nRun 'pip install \"beeai-framework[mcp]\"' to install."
    ) from e

from typing import Self

from pydantic import BaseModel

from beeai_framework.context import RunContext, storage
from beeai_framework.emitter import Emitter
from beeai_framework.logger import Logger
from beeai_framework.tools.tool import Tool
from beeai_framework.tools.types import JSONToolOutput, ToolRunOptions
from beeai_framework.utils.models import JSONSchemaModel
from beeai_framework.utils.strings import to_json, to_safe_word

logger = Logger(__name__)

__all__ = ["MCPClient", "MCPTool", "MCPToolOutput"]


def _omit_binary(value: Any) -> Any:
    """Replace base64 payloads (images, audio, blob resources) with a short placeholder.

    The model only receives the tool result as text, so a screenshot would otherwise reach it as
    hundreds of kilobytes of base64 that it cannot interpret.
    """
    if isinstance(value, list):
        return [_omit_binary(item) for item in value]
    if isinstance(value, ImageContent | AudioContent):
        return {**value.model_dump(exclude_none=True), "data": _placeholder(value.data, get_field(value, "mime_type"))}
    if isinstance(value, EmbeddedResource) and isinstance(value.resource, BlobResourceContents):
        resource = value.resource.model_dump(mode="json", exclude_none=True)
        resource["blob"] = _placeholder(value.resource.blob, get_field(value.resource, "mime_type"))
        return {**value.model_dump(mode="json", exclude_none=True), "resource": resource}
    return value


def _placeholder(data: str, mime_type: str | None) -> str:
    return f"<{len(data) * 3 // 4} bytes of {mime_type or 'binary data'} omitted>"


class MCPToolOutput(JSONToolOutput[Any]):
    """Keeps the full MCP result in ``result`` but leaves binary payloads out of the text sent to the model."""

    def get_text_content(self) -> str:
        return to_json(_omit_binary(self.result), sort_keys=False)


class MCPToolKwargs(TypedDict, total=False):
    smart_parsing: bool
    exclude_none: bool


class MCPTool(Tool[BaseModel, ToolRunOptions, MCPToolOutput]):
    """Tool implementation for Model Context Protocol."""

    def __init__(self, session: ClientSession, tool: MCPToolInfo, **options: Unpack[MCPToolKwargs]) -> None:
        """Initialize MCPTool with client and tool configuration."""
        smart_parsing = options.pop("smart_parsing", True)
        exclude_none = options.pop("exclude_none", False)

        super().__init__(dict(options))
        self._session = session
        self._session_provider: MCPSessionProvider | None = None
        self._tool = tool
        self._smart_parsing = smart_parsing
        self._exclude_none = exclude_none

    @property
    def name(self) -> str:
        return self._tool.name

    @property
    def description(self) -> str:
        return self._tool.description or "No available description, use the tool based on its name and schema."

    @property
    def input_schema(self) -> type[BaseModel]:
        return JSONSchemaModel.create(self.name, get_field(self._tool, "input_schema"))

    def _create_emitter(self) -> Emitter:
        return Emitter.root().child(
            namespace=["tool", "mcp", to_safe_word(self._tool.name)],
            creator=self,
        )

    # pyrefly: ignore [bad-param-name-override]
    async def _run(self, input_data: Any, options: ToolRunOptions | None, context: RunContext) -> MCPToolOutput:
        """Execute the tool with given input."""
        logger.debug(f"Executing tool {self._tool.name} with input: {input_data}")
        result = await asyncio.create_task(
            self._call_tool(input_data.model_dump(exclude_none=self._exclude_none, exclude_unset=True))
        )
        logger.debug(f"Tool result: {result}")

        data_result: Any = None
        structured_content = get_field(result, "structured_content")
        if structured_content is not None:
            data_result = structured_content
        else:
            if self._smart_parsing:
                chunks: list[Any] = []
                for chunk in result.content:
                    if isinstance(chunk, TextContent):
                        with contextlib.suppress(json.JSONDecodeError):
                            parsed = json.loads(chunk.text)
                            # Text such as "3.10" would reach the model as 3.1.
                            if not isinstance(parsed, int | float) or to_json(parsed) == chunk.text.strip():
                                chunk = parsed
                    chunks.append(chunk)

                data_result = chunks[0] if len(chunks) == 1 else chunks
            else:
                data_result = result.content

        if get_field(result, "is_error"):
            error_context = (result.meta or {}).get("error_context")
            raise ToolError(
                to_json(data_result, indent=4, sort_keys=False),
                context=error_context if isinstance(error_context, dict) else None,
            )

        return MCPToolOutput(data_result)

    async def _call_tool(self, arguments: dict[str, Any]) -> CallToolResult:
        # mcp 2.x keeps snapshots of the caller's contextvars (in-flight requests, timers) after the call returns.
        # Without the run context in them they don't keep this tool, and so its session, alive.
        storage.set(None)  # type: ignore[arg-type]
        provider = self._session_provider
        if provider is None:
            return await self._session.call_tool(name=self._tool.name, arguments=arguments)

        session = await provider.session()
        session = await provider.ensure_tools_listed(session)
        for retry in range(2):
            attempt = MCPToolCallAttempt()
            token = _active_tool_call.set(attempt)
            try:
                return await session.call_tool(name=self._tool.name, arguments=arguments)
            except Exception as error:
                _active_tool_call.reset(token)
                token = None
                if retry or not is_recoverable_session_error(error, request_sent=attempt.request_sent):
                    raise
                logger.warning(f"MCP session ended before completing {self._tool.name}; reconnecting once.")
                session = await provider.reconnect(session)
                session = await provider.ensure_tools_listed(session)
            finally:
                if token is not None:
                    _active_tool_call.reset(token)
        raise RuntimeError("Unreachable MCP tool retry state")

    @classmethod
    async def from_client(
        cls, client: MCPClientSource | ClientSession, **options: Unpack[MCPToolKwargs]
    ) -> list["MCPTool"]:
        if isinstance(client, ClientSession):
            return await cls.from_session(client, **options)

        manager = MCPSessionProvider(client)
        session = await manager.session()
        try:
            instance = await cls.from_session(session, **options)
        except BaseException:
            manager.destroy()
            raise
        if instance:
            manager.mark_tools_listed(session)
            manager.acquire(len(instance))
            for tool in instance:
                tool._session_provider = manager
        else:
            manager.destroy()
        return instance

    def __del__(self) -> None:
        provider = getattr(self, "_session_provider", None)
        if provider is not None:
            provider.release()

    @classmethod
    async def from_session(cls, session: ClientSession, **options: Unpack[MCPToolKwargs]) -> list["MCPTool"]:
        tools_result = await session.list_tools()
        tools = list(tools_result.tools)
        seen_cursors: set[str] = set()
        while (cursor := get_field(tools_result, "next_cursor")) is not None:
            if cursor in seen_cursors:
                logger.warning(f"MCP server repeated tools/list cursor {cursor!r}; stopping pagination.")
                break
            seen_cursors.add(cursor)
            tools_result = await session.list_tools(params=PaginatedRequestParams(cursor=cursor))
            tools.extend(tools_result.tools)
        return [MCPTool(session, tool, **options) for tool in tools]

    async def clone(self) -> Self:
        options = MCPToolKwargs(smart_parsing=self._smart_parsing, exclude_none=self._exclude_none)
        options.update(self._options or {})  # type: ignore

        cloned_cache = await self.cache.clone()
        tool = self.__class__(
            session=self._session,
            tool=self._tool.model_copy(),
            **options,
        )
        tool._session_provider = self._session_provider
        if self._session_provider is not None:
            self._session_provider.acquire()
        tool.middlewares.extend(self.middlewares)
        tool._cache = cloned_cache
        return tool
