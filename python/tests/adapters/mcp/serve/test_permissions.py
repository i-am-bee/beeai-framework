# Copyright 2026 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import asyncio
import importlib
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import pytest

pytest.importorskip("mcp", reason="Optional module [mcp] not installed.")
from mcp.types import ElicitResult

from beeai_framework.adapters.mcp.serve.server import MCPServer
from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.agents.requirement.requirements.ask_permission import AskPermissionRequirement
from beeai_framework.backend import AnyMessage
from beeai_framework.memory import UnconstrainedMemory
from beeai_framework.tools import AnyTool, tool
from beeai_framework.tools.mcp.utils.compat import MCP_V2, get_field
from beeai_framework.utils.io import io_confirm, io_read
from tests.agents._scripted import ScriptedChatModel, final_answer_message, tool_call_message

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

Reply = Callable[[str, dict[str, Any]], ElicitResult]


@pytest.fixture(autouse=True)
def no_console(monkeypatch: pytest.MonkeyPatch) -> None:
    async def read(prompt: str) -> str:
        raise AssertionError(f"The server's console was asked: {prompt}")

    monkeypatch.setattr("beeai_framework.utils.io._default_read", read)


@asynccontextmanager
async def connect(member: Any, reply: Reply | None, **client_options: Any) -> AsyncIterator[Any]:
    """Connects a client to the MCP server of the member, `reply` answers the elicitation requests."""
    server = MCPServer().register(member)
    server._register_members()

    async def elicit(_: Any, params: Any) -> ElicitResult:
        assert reply is not None
        return reply(params.message, get_field(params, "requested_schema"))

    callback = elicit if reply else None
    if MCP_V2:
        client_type: Any = importlib.import_module("mcp").Client
        options = {"mode": "legacy", **client_options}
        async with client_type(server._server, elicitation_callback=callback, **options) as client:
            yield client
    else:
        memory: Any = importlib.import_module("mcp.shared.memory")
        async with memory.create_connected_server_and_client_session(
            server._server, elicitation_callback=callback
        ) as client:
            yield client


async def call(client: Any, name: str, arguments: dict[str, Any]) -> tuple[bool, str]:
    result = await asyncio.wait_for(client.call_tool(name, arguments), 10)
    return bool(get_field(result, "is_error")), result.content[0].text


def make_pay_tool() -> tuple[AnyTool, list[int]]:
    paid: list[int] = []

    @tool
    def pay(amount: int) -> str:
        """Pays an invoice."""
        paid.append(amount)
        return f"paid {amount}"

    return pay, paid


def make_agent(pay: AnyTool) -> RequirementAgent:
    responses: list[list[AnyMessage]] = [[tool_call_message("pay", {"amount": 500})], [final_answer_message("Done")]]
    return RequirementAgent(
        name="payer",
        llm=ScriptedChatModel(responses),
        tools=[pay],
        requirements=[AskPermissionRequirement([pay])],
        memory=UnconstrainedMemory(),
    )


@pytest.mark.parametrize(("action", "expected"), [("accept", [500]), ("decline", []), ("cancel", [])])
async def test_client_decides_about_the_tool(action: Any, expected: list[int]) -> None:
    pay, paid = make_pay_tool()
    questions: list[str] = []

    def reply(message: str, schema: dict[str, Any]) -> ElicitResult:
        assert paid == []
        assert schema == {"type": "object", "properties": {}}
        questions.append(message)
        return ElicitResult(action=action)

    async with connect(make_agent(pay), reply) as client:
        failed, text = await call(client, "payer", {"input": "Pay the invoice"})

    assert not failed
    assert "Done" in text
    assert paid == expected
    assert len(questions) == 1
    assert "The agent wants to use the pay tool." in questions[0]
    assert "500" in questions[0]


async def test_client_without_elicitation_gets_an_error() -> None:
    pay, paid = make_pay_tool()
    async with connect(make_agent(pay), None) as client:
        failed, text = await call(client, "payer", {"input": "Pay the invoice"})

    assert failed
    assert "does not support elicitation" in text
    assert paid == []


@pytest.mark.skipif(not MCP_V2, reason="The protocol without a back-channel needs mcp 2.x.")
async def test_connection_without_a_back_channel_gets_an_error() -> None:
    pay, paid = make_pay_tool()
    async with connect(make_agent(pay), lambda *_: ElicitResult(action="accept"), mode="auto") as client:
        failed, text = await call(client, "payer", {"input": "Pay the invoice"})

    assert failed
    assert "can't be asked" in text
    assert paid == []


async def test_the_request_context_is_not_an_input() -> None:
    pay, _ = make_pay_tool()
    async with connect(make_agent(pay), None) as client:
        agent = (await client.list_tools()).tools[0]
        assert list(get_field(agent, "input_schema")["properties"]) == ["input"]
    async with connect(pay, None) as client:
        entry = (await client.list_tools()).tools[0]
        assert list(get_field(entry, "input_schema")["properties"]) == ["amount"]
        assert await call(client, "pay", {"amount": 3}) == (False, "paid 3")


@tool
async def register_user() -> str:
    """Asks for a name and for an approval."""
    name = await io_read("What is your name?")
    return f"{name}: {await io_confirm(f'Register {name}?')}"


async def test_served_tool_asks_the_client() -> None:
    def reply(message: str, schema: dict[str, Any]) -> ElicitResult:
        if message == "What is your name?":
            assert schema["required"] == ["answer"]
            return ElicitResult(action="accept", content={"answer": "Ada"})
        assert message == "Register Ada?"
        return ElicitResult(action="accept", content={})

    async with connect(register_user, reply) as client:
        assert await call(client, "register_user", {}) == (False, "Ada: True")


@pytest.mark.parametrize(
    "result", [ElicitResult(action="decline"), ElicitResult(action="cancel"), ElicitResult(action="accept")]
)
async def test_missing_answer_fails_the_tool(result: ElicitResult) -> None:
    async with connect(register_user, lambda *_: result) as client:
        failed, text = await call(client, "register_user", {})
    assert failed
    assert "has not answered" in text


async def test_concurrent_calls_do_not_mix_their_answers() -> None:
    @tool
    async def approve(item: str) -> str:
        """Asks for an approval."""
        return f"{item}: {await io_confirm(f'Approve {item}?')}"

    def reply(message: str, _: dict[str, Any]) -> ElicitResult:
        return ElicitResult(action="accept" if message == "Approve b?" else "decline")

    async with connect(approve, reply) as client:
        results = await asyncio.gather(call(client, "approve", {"item": "a"}), call(client, "approve", {"item": "b"}))
    assert results == [(False, "a: False"), (False, "b: True")]
