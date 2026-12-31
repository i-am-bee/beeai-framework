# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import contextlib
import inspect
from collections.abc import Callable, Mapping
from contextlib import (
    AbstractAsyncContextManager,
)
from typing import Any, Literal, Self

from pydantic import BaseModel, Field, RootModel

from beeai_framework.agents import AgentExecutionConfig, BaseAgent
from beeai_framework.backend import Role, UserMessage
from beeai_framework.logger import Logger
from beeai_framework.runnable import Runnable, RunnableOutput
from beeai_framework.serve import MemoryManager
from beeai_framework.serve.errors import FactoryAlreadyRegisteredError
from beeai_framework.serve.utils import agent_execution_options, checked_execution_config
from beeai_framework.template import PromptTemplate
from beeai_framework.tools.tool import AnyTool, Tool
from beeai_framework.tools.types import ToolOutput
from beeai_framework.utils.cloneable import Cloneable
from beeai_framework.utils.funcs import identity
from beeai_framework.utils.models import JSONSchemaModel
from beeai_framework.utils.strings import CustomJsonDump, to_json_serializable
from beeai_framework.utils.types import MaybeAsync

try:
    from mcp.server.auth.settings import AuthSettings
    from mcp.server.lowlevel.server import LifespanResultT
    from mcp.server.streamable_http_manager import (
        DEFAULT_MAX_REQUEST_BODY_SIZE,
        DEFAULT_MAX_SESSIONS,
        DEFAULT_SESSION_IDLE_TIMEOUT,
    )
    from mcp.server.transport_security import TransportSecuritySettings
    from mcp.types import CallToolResult as MCPCallToolResult
    from mcp.types import TextContent as MCPTextContent

    from beeai_framework.tools.mcp.utils.compat import MCP_V2

    if MCP_V2:  # FastMCP was renamed to MCPServer (mcp.server.mcpserver) in mcp 2.x
        import mcp.server.mcpserver.prompts as mcp_prompts  # pyrefly: ignore [missing-import]
        import mcp.server.mcpserver.resources as mcp_resources  # pyrefly: ignore [missing-import]
        import mcp.server.mcpserver.server as mcp_server  # pyrefly: ignore [missing-import]
        from mcp.server.mcpserver.context import Context as MCPContext  # pyrefly: ignore [missing-import]
        from mcp.server.mcpserver.prompts.base import Prompt as MCPPrompt  # pyrefly: ignore [missing-import]
        from mcp.server.mcpserver.prompts.base import PromptArgument  # pyrefly: ignore [missing-import]
        from mcp.server.mcpserver.server import MCPServer as MCPNativeServer  # pyrefly: ignore [missing-import]
        from mcp.server.mcpserver.tools.base import Tool as MCPNativeTool  # pyrefly: ignore [missing-import]
    else:
        import mcp.server.fastmcp.prompts as mcp_prompts  # pyrefly: ignore [missing-import]
        import mcp.server.fastmcp.resources as mcp_resources  # pyrefly: ignore [missing-import]
        import mcp.server.fastmcp.server as mcp_server  # pyrefly: ignore [missing-import]
        from mcp.server.fastmcp.prompts.base import Prompt as MCPPrompt  # pyrefly: ignore [missing-import]
        from mcp.server.fastmcp.prompts.base import PromptArgument  # pyrefly: ignore [missing-import]
        from mcp.server.fastmcp.server import Context as MCPContext  # pyrefly: ignore [missing-import]
        from mcp.server.fastmcp.server import FastMCP as MCPNativeServer  # pyrefly: ignore [missing-import]
        from mcp.server.fastmcp.tools.base import Tool as MCPNativeTool  # pyrefly: ignore [missing-import]
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "Optional module [mcp] not found.\nRun 'pip install \"beeai-framework[mcp]\"' to install."
    ) from e

from beeai_framework.adapters.mcp.serve._io import MCPIOContext
from beeai_framework.serve.server import Server
from beeai_framework.utils import ModelLike
from beeai_framework.utils.models import to_model

logger = Logger(__name__)

MCPServerTool = MaybeAsync[[Any], ToolOutput]
MCPServerEntry = mcp_prompts.Prompt | mcp_resources.Resource | MCPServerTool | MCPNativeTool


# pyrefly: ignore [invalid-inheritance] -- the base class depends on the installed mcp major version
class MCPSettings(mcp_server.Settings[LifespanResultT]):
    """Settings for the native MCP server.

    On mcp 1.x all of them are passed to the server constructor. On mcp 2.x the transport settings
    (host, port, paths, StreamableHTTP options, transport security) are passed when the server is run.
    """

    # Server settings
    debug: bool = Field(False)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field("INFO")

    # HTTP settings
    host: str = Field("127.0.0.1")
    port: int = Field(8000)
    mount_path: str = Field("/")
    sse_path: str = Field("/sse")
    message_path: str = Field("/messages/")
    streamable_http_path: str = Field("/mcp")

    # StreamableHTTP settings
    json_response: bool = Field(False)
    stateless_http: bool = Field(False)
    session_idle_timeout: float | None = Field(DEFAULT_SESSION_IDLE_TIMEOUT)
    max_request_body_size: int = Field(DEFAULT_MAX_REQUEST_BODY_SIZE)
    max_sessions: int | None = Field(DEFAULT_MAX_SESSIONS)

    # resource settings
    warn_on_duplicate_resources: bool = Field(True)

    # tool settings
    warn_on_duplicate_tools: bool = Field(True)

    # prompt settings
    warn_on_duplicate_prompts: bool = Field(True)

    dependencies: list[str] = Field(
        default_factory=list, description="List of dependencies to install in the server environment"
    )

    lifespan: Callable[[Any], AbstractAsyncContextManager[LifespanResultT]] | None = Field(
        None, description="Lifespan context manager"
    )

    auth: AuthSettings | None = None

    # Transport security settings (DNS rebinding protection)
    transport_security: TransportSecuritySettings | None = None


class MCPServerConfig(BaseModel):
    """Configuration for the MCPServer."""

    transport: Literal["stdio", "sse", "streamable-http"] = Field(
        "stdio", description="The transport protocol to use. Can be 'stdio', 'sse', or 'streamable-http'."
    )
    name: str = "MCP Server"
    instructions: str | None = None
    settings: MCPSettings | mcp_server.Settings = Field(default_factory=lambda: MCPSettings())


class MCPServer(
    Server[
        Any,
        MCPServerEntry,
        MCPServerConfig,
    ],
):
    def __init__(
        self, *, config: ModelLike[MCPServerConfig] | None = None, memory_manager: MemoryManager | None = None
    ) -> None:
        super().__init__(config=to_model(MCPServerConfig, config or MCPServerConfig()), memory_manager=memory_manager)
        settings = {name: value for name, value in self._config.settings if value is not None}
        server_options = _accepted_kwargs(MCPNativeServer.__init__, settings)
        self._server = MCPNativeServer(self._config.name, instructions=self._config.instructions, **server_options)
        self._transport_options = _accepted_kwargs(self._transport_runner(), settings)

        explicit = self._config.settings.model_fields_set & settings.keys()
        ignored = explicit - server_options.keys() - self._transport_options.keys()
        if ignored:
            logger.warning(
                f"MCP settings {sorted(ignored)} are not supported by the installed mcp package "
                f"for the '{self._config.transport}' transport and will be ignored."
            )
        self._execution_by_member: dict[Any, AgentExecutionConfig] = {}

    def _transport_runner(self) -> Callable[..., Any] | None:
        """The server method that takes the transport settings (mcp 2.x only; 1.x takes them in the constructor)."""
        if not MCP_V2:
            return None
        match self._config.transport:
            case "sse":
                return self._server.run_sse_async
            case "streamable-http":
                return self._server.run_streamable_http_async
            case _:
                return None

    def register(self, input: Any, *, execution: AgentExecutionConfig | None = None) -> Self:
        """Register a tool, prompt, resource or runnable.

        Args:
            input: The member to expose.
            execution: Run defaults for built-in agents. Fields set to None retain the agent's defaults.
        """
        execution = checked_execution_config(input, execution)
        super().register(input)
        if execution is not None and execution.model_dump(exclude_none=True):
            self._execution_by_member[input] = execution
        return self

    def serve(self) -> None:
        self._register_members()
        self._server.run(self._config.transport, **self._transport_options)

    async def aserve(self) -> None:
        self._register_members()
        match self._config.transport:
            case "stdio":
                return await self._server.run_stdio_async()
            case "sse":
                return await self._server.run_sse_async(**self._transport_options)
            case "streamable-http":
                return await self._server.run_streamable_http_async(**self._transport_options)
            case _:
                raise ValueError(f"Transport {self._config.transport} is not supported by this server.")

    def _register_members(self) -> None:
        for member in self.members:
            factory = type(self)._get_factory(member)
            execution = self._execution_by_member.get(member)
            # Only pass `execution` when it was given, so single-argument custom factories keep working.
            entry = factory(member) if execution is None else factory(member, execution=execution)  # type: ignore[call-arg]

            if isinstance(entry, MCPNativeTool):
                self._server._tool_manager._tools[entry.name] = entry
            elif isinstance(entry, mcp_prompts.Prompt):
                self._server.add_prompt(entry)
            elif isinstance(entry, mcp_resources.Resource):
                self._server.add_resource(entry)
            elif callable(entry):
                self._server.add_tool(fn=member.__name__, name=member.__name__, description=member.__doc__ or "")
            else:
                raise ValueError(f"Input type {type(member)} is not supported by this server.")

    @classmethod
    # pyrefly: ignore [bad-param-name-override]
    def _get_factory(
        cls, member: Any
    ) -> Callable[
        [Any],
        MCPServerEntry,
    ]:
        return (
            cls._factories.get(Tool)  # type: ignore
            if (type(member) not in cls._factories and isinstance(member, Tool) and Tool in cls._factories)
            else super()._get_factory(member)
        )


def _tool_factory(
    tool: AnyTool,
) -> MCPNativeTool:
    # `mcp_request_context` is injected by the server, it is not an input of the tool
    async def run(mcp_request_context: MCPContext | None = None, **kwargs: Any) -> MCPCallToolResult:
        cloned_tool = await tool.clone()
        try:
            with MCPIOContext(mcp_request_context):
                output: ToolOutput = await cloned_tool.run(kwargs)
        except Exception as e:
            error_context = getattr(e, "context", None) or {}
            meta = {"error_context": error_context} if error_context else None
            return MCPCallToolResult(
                content=[MCPTextContent(type="text", text=f"Error executing tool {tool.name}: {e}")],
                isError=True,
                _meta=meta,
            )

        return MCPCallToolResult(
            content=[MCPTextContent(type="text", text=output.get_text_content())],
            structuredContent=(res if isinstance(res := to_json_serializable(output), dict) else {"result": res})
            if isinstance(output, CustomJsonDump)  # (eg: JSONToolOutput/SearchToolOutput)
            else None,
            _meta={"is_empty": output.is_empty()},
        )

    class CustomToolSchema(tool.input_schema):  # type: ignore
        def model_dump_one_level(self) -> dict[str, Any]:
            if isinstance(self, JSONSchemaModel | RootModel):
                # `run` validates the input again, possibly against a newly generated class that rejects nested
                # instances of this one. Pass plain data without unset fields, as in a direct call of the tool.
                # pyrefly: ignore [missing-attribute]
                return self.model_dump(exclude_unset=True)

            kwargs: dict[str, Any] = {}
            for field_name in self.__class__.model_fields:
                kwargs[field_name] = getattr(self, field_name)
            return kwargs

    mcp_tool = MCPNativeTool.from_function(run, name=tool.name, description=tool.description, structured_output=False)
    mcp_tool.parameters = tool.input_schema.model_json_schema()
    mcp_tool.fn_metadata.arg_model = CustomToolSchema
    if not MCP_V2:  # mcp 2.x passes a returned CallToolResult through as is (including is_error and _meta)
        object.__setattr__(
            mcp_tool.fn_metadata,
            "convert_result",
            # The FastMCP server allows either returning a structured output or a message. We want to support both.
            # Based on https://github.com/modelcontextprotocol/python-sdk
            # ... return a tuple of (content, structured_data)
            # Error results are passed through as CallToolResult so the lowlevel server
            # preserves isError and _meta (the tuple path reconstructs with isError=False).
            lambda result: result if result.isError else (result.content, result.structuredContent),
        )

    return mcp_tool


def _accepted_kwargs(fn: Callable[..., Any] | None, values: Mapping[str, Any]) -> dict[str, Any]:
    """Select the values that `fn` takes as keyword arguments."""
    if fn is None:
        return {}
    parameters = inspect.signature(fn).parameters
    return {name: value for name, value in values.items() if name in parameters}


with contextlib.suppress(FactoryAlreadyRegisteredError):
    MCPServer.register_factory(Tool, _tool_factory)


def _runnable_factory(
    runnable: Runnable[Any],
    *,
    execution: AgentExecutionConfig | None = None,
) -> MCPNativeTool:
    class Msg(BaseModel):
        role: Role | str
        content: str

    # `mcp_request_context` is injected by the server, it is not an input of the tool
    async def run(input: str, mcp_request_context: MCPContext | None = None) -> Msg:
        cloned_runnable = await runnable.clone() if isinstance(runnable, Cloneable) else runnable
        with MCPIOContext(mcp_request_context):
            # pyrefly: ignore [missing-attribute]
            result: RunnableOutput = await cloned_runnable.run(
                [UserMessage(input)], **agent_execution_options(execution)
            )
        return Msg(role=result.last_message.role, content=result.last_message.text)

    name = runnable.meta.name if isinstance(runnable, BaseAgent) else runnable.__class__.__name__
    description = runnable.meta.description if isinstance(runnable, BaseAgent) else runnable.__class__.__doc__ or None

    return MCPNativeTool.from_function(run, name=name, description=description, structured_output=True)


def _prompt_template_factory(instance: PromptTemplate[Any]) -> MCPPrompt:
    return MCPPrompt(
        name=instance.name,
        title=instance.name,
        description=instance.description,
        arguments=[
            PromptArgument(name=k, description=v.description, required=v.is_required())
            for k, v in instance.input_schema.model_fields.items()
        ],
        fn=lambda **kwargs: instance.render(kwargs),
    )


with contextlib.suppress(FactoryAlreadyRegisteredError):
    MCPServer.register_factory(Runnable, _runnable_factory)

with contextlib.suppress(FactoryAlreadyRegisteredError):
    MCPServer.register_factory(mcp_resources.Resource, identity)

with contextlib.suppress(FactoryAlreadyRegisteredError):
    MCPServer.register_factory(mcp_prompts.Prompt, identity)

with contextlib.suppress(FactoryAlreadyRegisteredError):
    MCPServer.register_factory(MCPNativeTool, identity)

with contextlib.suppress(FactoryAlreadyRegisteredError):
    MCPServer.register_factory(PromptTemplate, _prompt_template_factory)
