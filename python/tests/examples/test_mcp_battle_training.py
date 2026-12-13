# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for the battle.training Streamable HTTP MCP example."""

import json
import socket
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import anyio
import pytest

pytest.importorskip("mcp", reason="Optional module [mcp] not installed.")

from mcp import ClientSession
from mcp.server.lowlevel import Server
from mcp.shared.memory import create_client_server_memory_streams
from mcp.types import (
    CallToolRequestParams,
    CallToolResult,
    ListToolsRequest,
    ListToolsResult,
    PaginatedRequestParams,
    TextContent,
)
from mcp.types import Tool as MCPToolInfo

from beeai_framework.backend import AssistantMessage
from beeai_framework.backend.chat import ChatModel
from beeai_framework.backend.constants import ProviderName
from beeai_framework.backend.message import MessageToolCallContent
from beeai_framework.backend.types import ChatModelInput, ChatModelOutput
from beeai_framework.context import RunContext
from beeai_framework.tools.mcp import MCPTool
from beeai_framework.tools.mcp.utils.compat import MCP_V2
from examples.tools.mcp.mcp_battle_training import (
    BLOCKED_TOOLS,
    DEFAULT_MCP_URL,
    MAX_CONTROLLER_BYTES,
    READ_ONLY_TOOLS,
    WRITE_TOOLS,
    ValidateBattleControllerInput,
    ValidateBattleControllerTool,
    build_http_headers,
    classify_arena_tools,
    create_battle_training_agent,
    create_mcp_http_client,
    select_arena_tools,
    validate_controller_source,
    validate_mcp_url,
)

pytestmark = pytest.mark.unit

VALID_ARMOR_S3_CONTROLLER = """
// Safe Season 3 Combined Arms controller (does not call fetch() or Date.now()).
function draft(h) {
  return ["scout", "tank", "tank", "artillery"];
}
function hello(h) {
  return { passable: h.rules.terrainSpeed };
}
function tick(o) {
  return { orders: [] };
}
"""

INVALID_ARMOR_NO_PASSABILITY = """
function hello(h) {
  return {};
}
function tick(o) {
  return { orders: [] };
}
"""


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Unit tests must not open a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)


def _tool_info(name: str, properties: dict[str, Any] | None = None, required: list[str] | None = None) -> MCPToolInfo:
    return MCPToolInfo.model_validate(
        {
            "name": name,
            "description": f"Synthetic {name} tool",
            "inputSchema": {
                "type": "object",
                "properties": properties or {},
                "required": required or [],
            },
        }
    )


def _arena_tool_catalog() -> list[MCPToolInfo]:
    return [
        _tool_info("get_started"),
        _tool_info("get_rules", {"theater": {"type": "string"}}),
        _tool_info("get_starter", {"theater": {"type": "string"}}),
        _tool_info("get_ladder"),
        _tool_info("get_live"),
        _tool_info("whoami"),
        _tool_info("create_account", {"handle": {"type": "string"}}, ["handle"]),
        _tool_info(
            "upload_version",
            {
                "bot": {"type": "string"},
                "label": {"type": "string"},
                "source": {"type": "string"},
            },
            ["bot", "label", "source"],
        ),
        _tool_info("set_payout_wallet", {"address": {"type": "string"}}, ["address"]),
        _tool_info("unlisted_experimental_tool"),
    ]


def _make_memory_server(
    tools: list[MCPToolInfo],
    call_handler: Callable[[str, dict[str, Any]], Awaitable[CallToolResult]],
) -> Server:
    async def list_tools(_cursor: str | None) -> ListToolsResult:
        return ListToolsResult(tools=tools)

    if MCP_V2:

        async def on_list_tools(_ctx: Any, params: PaginatedRequestParams | None) -> ListToolsResult:
            return await list_tools(params.cursor if params else None)

        async def on_call_tool(_ctx: Any, params: CallToolRequestParams) -> CallToolResult:
            return await call_handler(params.name, params.arguments or {})

        return Server("battle-training-fixture", on_list_tools=on_list_tools, on_call_tool=on_call_tool)

    server = Server("battle-training-fixture")

    @getattr(server, "list_tools")()  # noqa: B009
    async def handle_list(request: ListToolsRequest) -> ListToolsResult:
        return await list_tools(request.params.cursor if request.params else None)

    @getattr(server, "call_tool")()  # noqa: B009
    async def handle_call(name: str, arguments: dict[str, Any]) -> CallToolResult:
        return await call_handler(name, arguments)

    return server


@asynccontextmanager
async def _connected_mcp_tools(
    call_log: list[tuple[str, dict[str, Any]]],
) -> AsyncGenerator[list[MCPTool], None]:
    async def handle_call(name: str, arguments: dict[str, Any]) -> CallToolResult:
        call_log.append((name, dict(arguments)))
        payload = {"tool": name, "ok": True, "version": "s3.0.1"}
        return CallToolResult(content=[TextContent(type="text", text=json.dumps(payload))])

    server = _make_memory_server(_arena_tool_catalog(), handle_call)
    async with (
        create_client_server_memory_streams() as (client_streams, server_streams),
        anyio.create_task_group() as tg,
    ):

        async def run_server() -> None:
            await server.run(*server_streams, server.create_initialization_options())

        tg.start_soon(run_server)
        try:
            async with ClientSession(*client_streams) as session:
                await session.initialize()
                yield await MCPTool.from_session(session)
        finally:
            tg.cancel_scope.cancel()


class ScriptedModel(ChatModel):
    """Deterministic local ChatModel driving RequirementAgent through scripted tool calls."""

    def __init__(self, steps: list[tuple[str, dict[str, Any]]]) -> None:
        super().__init__(
            allow_parallel_tool_calls=False,
            retry_on_empty_response=False,
            fix_invalid_tool_calls=False,
            tool_call_fallback_via_response_format=False,
        )
        self.steps = steps
        self.calls = 0
        self.offered_tools: list[list[str]] = []

    @property
    def model_id(self) -> str:
        return "synthetic-battle-training-model"

    @property
    def provider_id(self) -> ProviderName:
        return "openai"

    async def _create(self, input: ChatModelInput, run: RunContext) -> ChatModelOutput:
        self.calls += 1
        self.offered_tools.append([tool.name for tool in (input.tools or [])])
        if self.calls <= len(self.steps):
            name, args = self.steps[self.calls - 1]
        else:
            name, args = ("final_answer", {"response": "done"})
        return ChatModelOutput(
            output=[
                AssistantMessage(
                    MessageToolCallContent(
                        id=str(self.calls),
                        tool_name=name,
                        args=json.dumps(args),
                    )
                )
            ]
        )

    async def _create_stream(self, input: ChatModelInput, run: RunContext) -> AsyncGenerator[ChatModelOutput]:
        yield await self._create(input, run)


def test_validate_mcp_url() -> None:
    assert validate_mcp_url(DEFAULT_MCP_URL) == DEFAULT_MCP_URL
    for bad in (
        "",
        "http://api.battle.training/mcp",
        "https://user:pass@api.battle.training/mcp",
        "https://api.battle.training/mcp?token=1",
        "https://api.battle.training/mcp#frag",
        "https://api.battle.training/mcp\n",
    ):
        with pytest.raises(ValueError):
            validate_mcp_url(bad)


def test_build_http_headers_and_client_transport() -> None:
    public_headers = build_http_headers()
    assert "User-Agent" in public_headers
    assert "Authorization" not in public_headers

    blank_headers = build_http_headers(api_key="   ")
    assert "Authorization" not in blank_headers

    auth_headers = build_http_headers(api_key=" bt_secret_token ")
    assert auth_headers["Authorization"] == "Bearer bt_secret_token"

    with pytest.raises(ValueError):
        build_http_headers(user_agent="   ")

    client = create_mcp_http_client(api_key="bt_secret_token")
    expected_module = "httpx2" if MCP_V2 else "httpx"
    assert type(client).__module__.startswith(expected_module)
    assert client.follow_redirects is False
    assert client.headers["Authorization"] == "Bearer bt_secret_token"


def test_validate_controller_source_armor_and_other_theaters() -> None:
    valid = validate_controller_source(VALID_ARMOR_S3_CONTROLLER, theater="armor")
    assert valid.passed is True
    assert valid.errors == []
    assert valid.warnings == []
    assert len(valid.source_sha256) == 64

    missing_passability = validate_controller_source(INVALID_ARMOR_NO_PASSABILITY, theater="armor")
    assert missing_passability.passed is False
    assert any("terrainSpeed" in err for err in missing_passability.errors)

    space_src = "function hello(h) { return {}; }\nfunction tick(o) { return { thrust: [] }; }\n"
    space_res = validate_controller_source(space_src, theater="space")
    assert space_res.passed is True
    assert space_res.warnings == []

    sub_src = "function draft() { return ['ssn']; }\nfunction hello(h) {}\nfunction tick(o) { return {}; }\n"
    assert validate_controller_source(sub_src, theater="sub").passed is True

    air_src = "function draft() { return ['kestrel']; }\nfunction hello(h) {}\nfunction tick(o) { return {}; }\n"
    assert validate_controller_source(air_src, theater="air").passed is True

    # Object-method syntax matching the official battle.training starters, plus a URL literal with "//".
    starter_style = (
        'const docs = "https://battle.training";\n'
        "export default {\n"
        "  draft(h) { return ['tank', 'tank', 'scout', 'scout']; },\n"
        "  hello(h) { return h.rules.terrainSpeed[0] > 0; },\n"
        "  tick(o) { return { tick: o.tick, units: [] }; },\n"
        "};\n"
    )
    starter_res = validate_controller_source(starter_style, theater="armor")
    assert starter_res.passed is True
    assert starter_res.errors == []
    assert starter_res.warnings == []


def test_validate_controller_source_rejects_broken_or_unsafe_code() -> None:
    assert validate_controller_source("   ", theater="armor").passed is False

    missing_tick = validate_controller_source(
        "function hello(h) { return h.rules.terrainSpeed; }",
        theater="armor",
    )
    assert missing_tick.passed is False
    assert any("tick()" in err for err in missing_tick.errors)

    unsafe = validate_controller_source(
        "function tick(o) { const t = Date.now(); fetch('https://x'); return {}; }",
        theater="space",
    )
    assert unsafe.passed is False
    assert any("fetch()" in err for err in unsafe.errors)
    assert any("Date" in err for err in unsafe.errors)

    oversized = "function tick(o) { return {}; }\n//" + ("x" * MAX_CONTROLLER_BYTES)
    oversized_res = validate_controller_source(oversized, theater="space")
    assert oversized_res.passed is False
    assert any("exceeding" in err for err in oversized_res.errors)


@pytest.mark.asyncio
async def test_validator_tool_tracks_passing_hashes_and_clones() -> None:
    tool = ValidateBattleControllerTool()

    fail_out = await tool.run(ValidateBattleControllerInput(source=INVALID_ARMOR_NO_PASSABILITY, theater="armor"))
    assert fail_out.result.passed is False
    assert tool.validated_hashes == set()

    pass_out = await tool.run(ValidateBattleControllerInput(source=VALID_ARMOR_S3_CONTROLLER, theater="armor"))
    assert pass_out.result.passed is True
    assert pass_out.result.source_sha256 in tool.validated_hashes

    cloned = await tool.clone()
    assert cloned.validated_hashes == tool.validated_hashes
    cloned.validated_hashes.clear()
    assert pass_out.result.source_sha256 in tool.validated_hashes


@pytest.mark.asyncio
async def test_tool_classification_and_least_privilege_selection() -> None:
    call_log: list[tuple[str, dict[str, Any]]] = []
    async with _connected_mcp_tools(call_log) as discovered:
        tiers = classify_arena_tools(discovered)
        assert set(tiers["read_only"]).issubset(READ_ONLY_TOOLS)
        assert tiers["account_read"] == ["whoami"]
        assert set(tiers["write"]).issubset(WRITE_TOOLS)
        assert tiers["blocked"] == list(BLOCKED_TOOLS)
        assert tiers["unrecognized"] == ["unlisted_experimental_tool"]

        read_only = select_arena_tools(discovered)
        read_only_names = {tool.name for tool in read_only}
        assert read_only_names == {"get_started", "get_rules", "get_starter", "get_ladder", "get_live"}
        assert "whoami" not in read_only_names
        assert "upload_version" not in read_only_names
        assert "set_payout_wallet" not in read_only_names
        assert "unlisted_experimental_tool" not in read_only_names

        with_key = select_arena_tools(discovered, has_api_key=True)
        assert "whoami" in {tool.name for tool in with_key}
        assert "upload_version" not in {tool.name for tool in with_key}

        with_writes = select_arena_tools(discovered, enable_write_tools=True, has_api_key=True)
        write_names = {tool.name for tool in with_writes}
        assert {"create_account", "upload_version", "whoami"}.issubset(write_names)
        assert "set_payout_wallet" not in write_names
        assert "unlisted_experimental_tool" not in write_names


@pytest.mark.asyncio
async def test_requirement_agent_blocks_upload_until_validation_passes() -> None:
    call_log: list[tuple[str, dict[str, Any]]] = []
    async with _connected_mcp_tools(call_log) as discovered:
        model = ScriptedModel(
            steps=[
                ("get_rules", {"theater": "armor"}),
                (
                    "validate_battle_controller",
                    {"source": INVALID_ARMOR_NO_PASSABILITY, "theater": "armor"},
                ),
                (
                    "validate_battle_controller",
                    {"source": VALID_ARMOR_S3_CONTROLLER, "theater": "armor"},
                ),
                (
                    "upload_version",
                    {"bot": "beeai-demo", "label": "v1", "source": VALID_ARMOR_S3_CONTROLLER},
                ),
                ("final_answer", {"response": "Uploaded validated Season 3 controller."}),
            ]
        )
        agent, validator = create_battle_training_agent(
            model,
            discovered,
            theater="armor",
            enable_write_tools=True,
            has_api_key=True,
        )

        result = await agent.run("Inspect rules, validate controller, then upload.")

        assert result.last_message.text == "Uploaded validated Season 3 controller."
        # Step 1 (before get_rules): neither validate_battle_controller nor upload_version is allowed.
        assert "get_rules" in model.offered_tools[0]
        assert "validate_battle_controller" not in model.offered_tools[0]
        assert "upload_version" not in model.offered_tools[0]
        assert "set_payout_wallet" not in model.offered_tools[0]
        # Step 2 (after get_rules): validation is unlocked, upload_version still blocked.
        assert "validate_battle_controller" in model.offered_tools[1]
        assert "upload_version" not in model.offered_tools[1]
        # Step 3 (after FAILING validation): upload_version remains blocked by custom_checks.
        assert "upload_version" not in model.offered_tools[2]
        # Step 4 (after PASSING validation): upload_version is unlocked.
        assert "upload_version" in model.offered_tools[3]
        assert len(validator.validated_hashes) == 1
        assert [name for name, _args in call_log] == ["get_rules", "upload_version"]
