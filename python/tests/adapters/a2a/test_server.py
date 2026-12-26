# Copyright 2026 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import asyncio
import signal
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal
from unittest.mock import AsyncMock, Mock

import a2a.client as a2a_client
import a2a.types as a2a_types
import httpx
import pytest
from a2a.server.request_handlers import DefaultRequestHandler
from starlette.applications import Starlette

import beeai_framework.adapters.a2a.serve.server as a2a_server
from beeai_framework.adapters.a2a.agents import A2AAgent
from beeai_framework.adapters.a2a.serve.server import A2AServer, A2AServerConfig, A2AServerMetadata
from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.backend import (
    AnyMessage,
    AssistantMessage,
    CustomMessageContent,
    MessageFileContent,
    MessageTextContent,
    UserMessage,
)
from beeai_framework.emitter import Emitter
from beeai_framework.memory import UnconstrainedMemory
from beeai_framework.runnable import AnyRunnable, Runnable, RunnableOutput, runnable_entry
from tests.agents._scripted import ScriptedChatModel, final_answer_message, tool_call_message, weather_tool

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

BASE_URL = "http://testserver"


def make_agent() -> RequirementAgent:
    responses: list[list[AnyMessage]] = [
        [tool_call_message("weather_tool", {"city": "Prague"})],
        [final_answer_message("sunny in Prague")],
    ]
    return RequirementAgent(llm=ScriptedChatModel(responses * 2), tools=[weather_tool], memory=UnconstrainedMemory())


class Transcript(Runnable[RunnableOutput]):
    """Replies with the text of every message it receives."""

    @property
    def emitter(self) -> Emitter:
        return Emitter.root().child(namespace=["transcript"], creator=self)

    @runnable_entry
    async def run(self, input: list[AnyMessage], /, **kwargs: Any) -> RunnableOutput:
        return RunnableOutput(output=[AssistantMessage(" | ".join(message.text for message in input))])


def build_app(
    monkeypatch: pytest.MonkeyPatch,
    config: A2AServerConfig,
    metadata: A2AServerMetadata,
    runnable: AnyRunnable | None = None,
) -> Starlette:
    """Returns the app that A2AServer.serve hands to uvicorn."""
    apps: list[Starlette] = []
    monkeypatch.setattr(a2a_server.uvicorn, "run", lambda app, **_: apps.append(app))
    A2AServer(config=config).register(runnable or make_agent(), **metadata).serve()
    return apps[0]


@asynccontextmanager
async def serve(app: Starlette) -> AsyncIterator[httpx.AsyncClient]:
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE_URL) as client,
    ):
        yield client


def send_v0_3_message(text: str) -> dict[str, Any]:
    message = {"kind": "message", "messageId": "message-0.3", "role": "user", "parts": [{"kind": "text", "text": text}]}
    return {"jsonrpc": "2.0", "id": 1, "method": "message/send", "params": {"message": message}}


@pytest.mark.parametrize("protocol", ["jsonrpc", "http_json"])
async def test_app_serves_a2a_clients(protocol: str, monkeypatch: pytest.MonkeyPatch) -> None:
    app = build_app(monkeypatch, A2AServerConfig(protocol=protocol), {"url": BASE_URL})  # type: ignore[arg-type]

    async with serve(app) as client:
        card = await a2a_client.A2ACardResolver(client, BASE_URL).get_agent_card()
        agent = A2AAgent(agent_card=card, memory=UnconstrainedMemory())
        response = await agent.run("Weather in Prague?", httpx_client=client)

    assert response.last_message.text == "sunny in Prague"
    assert response.event.status_update.status.state == a2a_types.TaskState.TASK_STATE_COMPLETED


async def test_app_keeps_the_conversation_with_a_served_runnable(monkeypatch: pytest.MonkeyPatch) -> None:
    app = build_app(monkeypatch, A2AServerConfig(protocol="jsonrpc"), {"url": BASE_URL}, Transcript())

    async with serve(app) as client:
        card = await a2a_client.A2ACardResolver(client, BASE_URL).get_agent_card()
        agent = A2AAgent(agent_card=card, memory=UnconstrainedMemory())
        await agent.run("Hello", httpx_client=client)
        response = await agent.run("Again", httpx_client=client)

    assert response.last_message.text == "Hello | Hello | Again"
    assert not response.event.message.task_id


async def test_app_serves_v0_3_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    app = build_app(monkeypatch, A2AServerConfig(protocol="jsonrpc"), {"url": BASE_URL})

    async with serve(app) as client:
        card = (await client.get("/.well-known/agent-card.json")).json()
        result = (await client.post("/", json=send_v0_3_message("Weather in Prague?"))).json()["result"]

    assert (card["url"], card["preferredTransport"], card["protocolVersion"]) == (BASE_URL, "JSONRPC", "0.3")
    assert [(item["protocolBinding"], item["protocolVersion"]) for item in card["supportedInterfaces"]] == [
        ("JSONRPC", "1.0"),
        ("JSONRPC", "0.3"),
    ]
    assert (result["kind"], result["status"]["state"]) == ("task", "completed")
    assert result["status"]["message"]["parts"] == [{"kind": "text", "text": "sunny in Prague"}]


async def test_app_without_v0_3_compat_rejects_v0_3_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    app = build_app(monkeypatch, A2AServerConfig(protocol="jsonrpc", enable_v0_3_compat=False), {"url": BASE_URL})

    async with serve(app) as client:
        card = (await client.get("/.well-known/agent-card.json")).json()
        response = (await client.post("/", json=send_v0_3_message("Weather in Prague?"))).json()

    assert [item["protocolVersion"] for item in card["supportedInterfaces"]] == ["1.0"]
    assert "url" not in card
    assert "error" in response


@pytest.mark.parametrize("protocol", ["jsonrpc", "http_json"])
async def test_app_reports_health_and_closes_the_handler(
    protocol: Literal["jsonrpc", "http_json"], monkeypatch: pytest.MonkeyPatch
) -> None:
    closed: list[bool] = []

    async def aclose(self: DefaultRequestHandler) -> None:
        closed.append(True)

    monkeypatch.setattr(DefaultRequestHandler, "aclose", aclose)
    app = build_app(monkeypatch, A2AServerConfig(protocol=protocol), {})

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE_URL) as client:
        assert (await client.get("/health")).status_code == 503
        async with app.router.lifespan_context(app):
            assert (await client.get("/health")).text == "ok"
        assert (await client.get("/health")).status_code == 503

    assert closed == [True]


@pytest.mark.parametrize("sig", [None, signal.SIGINT, signal.SIGTERM])
async def test_grpc_server_shutdown(monkeypatch: pytest.MonkeyPatch, sig: signal.Signals | None) -> None:
    # A loop without signal support relies on the agent card server exiting.
    register = Mock(side_effect=NotImplementedError if sig is None else None)
    monkeypatch.setattr(asyncio.get_running_loop(), "add_signal_handler", register)
    set_signal = Mock()
    monkeypatch.setattr(signal, "signal", set_signal)
    logger = Mock()
    monkeypatch.setattr(a2a_server, "logger", logger)
    grpc_server = Mock(start=AsyncMock(), stop=AsyncMock(), wait_for_termination=AsyncMock())
    monkeypatch.setattr(a2a_server.grpc.aio, "server", lambda: grpc_server)
    monkeypatch.setattr(a2a_server.a2a_routes, "create_agent_card_routes", lambda _: [])
    monkeypatch.setattr(a2a_server.reflection, "enable_server_reflection", Mock())

    async def serve_card() -> None:
        grpc_server.start.assert_awaited_once_with()
        if sig is not None:
            callbacks = dict(call.args for call in register.call_args_list)
            assert set(callbacks) == {signal.SIGINT, signal.SIGTERM}
            await callbacks[sig]()

    http_server = Mock(serve=AsyncMock(side_effect=serve_card), should_exit=False)
    monkeypatch.setattr(a2a_server.uvicorn, "Server", lambda _: http_server)
    handler = Mock(aclose=AsyncMock())
    server = A2AServer(config=A2AServerConfig(protocol="grpc"))
    await server._start_grpc_server(a2a_types.AgentCard(), handler)

    http_server.serve.assert_awaited_once_with()
    assert http_server.should_exit
    grpc_server.stop.assert_awaited_once_with(5)
    handler.aclose.assert_awaited_once_with()
    logger.info.assert_any_call("grpc server started at 0.0.0.0:9999")
    set_signal.assert_not_called()


async def test_grpc_server_stops_gracefully_after_ctrl_c_without_signal_handlers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(asyncio.get_running_loop(), "add_signal_handler", Mock(side_effect=NotImplementedError))
    stopped: list[float] = []

    async def stop(grace: float) -> None:
        await asyncio.sleep(0)  # a pending cancellation would be raised here
        stopped.append(grace)

    grpc_server = Mock(start=AsyncMock(), stop=stop)
    monkeypatch.setattr(a2a_server.grpc.aio, "server", lambda: grpc_server)
    monkeypatch.setattr(a2a_server.a2a_routes, "create_agent_card_routes", lambda _: [])
    monkeypatch.setattr(a2a_server.reflection, "enable_server_reflection", Mock())

    async def serve_card() -> None:
        # uvicorn re-raises SIGINT when it exits and asyncio.run() then cancels the main task
        main_task.cancel()

    monkeypatch.setattr(a2a_server.uvicorn, "Server", lambda _: Mock(serve=serve_card))
    handler = Mock(aclose=AsyncMock())
    server = A2AServer(config=A2AServerConfig(protocol="grpc"))
    main_task = asyncio.create_task(server._start_grpc_server(a2a_types.AgentCard(), handler))
    with pytest.raises(asyncio.CancelledError):
        await main_task

    assert stopped == [5]
    handler.aclose.assert_awaited_once_with()


async def test_a2a_agent_sends_files_to_the_server(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = ScriptedChatModel([[final_answer_message("a PNG")]])

    async def clone(self: ScriptedChatModel) -> ScriptedChatModel:
        return self  # the server clones the agent per request, keep the inputs observable

    monkeypatch.setattr(ScriptedChatModel, "clone", clone)
    apps: list[Starlette] = []
    monkeypatch.setattr(a2a_server.uvicorn, "run", lambda app, **_: apps.append(app))
    agent = RequirementAgent(llm=llm, memory=UnconstrainedMemory())
    A2AServer(config=A2AServerConfig(protocol="jsonrpc")).register(agent, url=BASE_URL).serve()

    file = MessageFileContent(file_data="iVBORw0KGgo=", format="image/png", filename="logo.png")
    async with serve(apps[0]) as client:
        card = await a2a_client.A2ACardResolver(client, BASE_URL).get_agent_card()
        remote = A2AAgent(agent_card=card, memory=UnconstrainedMemory())
        response = await remote.run(
            [UserMessage([MessageTextContent(text="What is this?"), file])], httpx_client=client
        )

    assert response.last_message.text == "a PNG"
    received = llm.inputs[0].messages[-1]
    assert "What is this?" in received.text
    files = [content.model_dump() for content in received.content if isinstance(content, CustomMessageContent)]
    assert files == [
        {"type": "file", "file": {"file_data": "iVBORw0KGgo=", "format": "image/png", "filename": "logo.png"}}
    ]
