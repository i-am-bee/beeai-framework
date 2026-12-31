# Copyright 2026 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from typing import Any, Self

from typing_extensions import Unpack

from beeai_framework.errors import FrameworkError
from beeai_framework.utils.io import IOConfirmKwargs, format_confirm_prompt, setup_io_context

try:
    from mcp.types import ClientCapabilities, ElicitationCapability

    from beeai_framework.tools.mcp.utils.compat import MCP_V2

    if MCP_V2:
        from mcp.server.mcpserver.exceptions import ToolError as MCPToolError  # pyrefly: ignore [missing-import]
    else:
        from mcp.server.fastmcp.exceptions import ToolError as MCPToolError  # pyrefly: ignore [missing-import]
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "Optional module [mcp] not found.\nRun 'pip install \"beeai-framework[mcp]\"' to install."
    ) from e


class MCPIOContext:
    """Sends the questions of a served member to the MCP client as elicitation requests.

    The console must not be used: with the stdio transport it carries the MCP messages.
    """

    def __init__(self, context: Any | None) -> None:
        self._context = context
        self._cleanup: Callable[[], None] = lambda: None
        self._error: MCPToolError | None = None

    def __enter__(self) -> Self:
        # pyrefly: ignore [bad-argument-type]
        self._cleanup = setup_io_context(read=self._read, confirm=self._confirm)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._cleanup()
        self._cleanup = lambda: None
        # an agent wraps the error of a callback, tell the client why it wasn't asked
        if exc_val is not None and self._error is not None:
            raise self._error from exc_val

    async def _read(self, prompt: str) -> str:
        schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
        result = await self._elicit(prompt, schema)
        answer = (result.content or {}).get("answer")
        if result.action != "accept" or not isinstance(answer, str):
            raise FrameworkError(f"The MCP client has not answered the question: {prompt}")
        return answer

    async def _confirm(self, prompt: str, **kwargs: Unpack[IOConfirmKwargs]) -> bool:
        # without any field the user only accepts or declines
        message = format_confirm_prompt(prompt, kwargs.get("data"))
        result = await self._elicit(message, {"type": "object", "properties": {}})
        return bool(result.action == "accept")

    async def _elicit(self, message: str, schema: dict[str, Any]) -> Any:
        session = self._context.session if self._context else None
        if not session or not session.check_client_capability(ClientCapabilities(elicitation=ElicitationCapability())):
            # a client that can't be asked may never reply
            self._error = MCPToolError(f"The MCP client does not support elicitation, so it can't be asked: {message}")
            raise self._error
        assert self._context is not None
        # a JSON response of mcp 1.x carries only the result, the client gets the rest on its standalone stream
        json_response = not MCP_V2 and self._context.fastmcp.settings.json_response
        try:
            return await session.elicit_form(message, schema, None if json_response else self._context.request_id)
        except Exception as e:  # e.g. the client refused the request or the connection can't carry it
            self._error = MCPToolError(f"The MCP client can't be asked ({e}): {message}")
            raise self._error from e
