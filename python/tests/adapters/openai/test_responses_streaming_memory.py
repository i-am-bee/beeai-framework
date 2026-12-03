# Copyright 2026 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

"""A streamed Responses turn keeps a conversation the next turn can be sent back to the model.

The agent answers a turn through tools, and the stream reports each tool step as an output item. Those
steps belong to the response; they are not messages of the conversation, because nothing answers their
tool calls. Storing them leaves the next request carrying assistant tool calls without tool results,
which OpenAI and Anthropic both reject.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest

from beeai_framework.adapters.openai.serve._factories import _requirement_agent_factory
from beeai_framework.adapters.openai.serve.responses.api import ResponsesAPI
from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.backend import AssistantMessage
from beeai_framework.memory import UnconstrainedMemory
from beeai_framework.serve.utils import UnlimitedMemoryManager
from tests.agents._scripted import ScriptedChatModel, final_answer_message, tool_call_message, weather_tool

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

CONVERSATION = "conversation-1"


def api(llm: ScriptedChatModel, memory_manager: UnlimitedMemoryManager) -> ResponsesAPI:
    agent = RequirementAgent(llm=llm, tools=[weather_tool], memory=UnconstrainedMemory())
    return ResponsesAPI(
        get_openai_model=lambda _: _requirement_agent_factory(agent, metadata={"name": "agent"}),
        memory_manager=memory_manager,
        api_key="test",
    )


@asynccontextmanager
async def client_for(api: ResponsesAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with (
        api.app.router.lifespan_context(api.app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api.app),
            base_url="http://test",
            headers={"Authorization": "Bearer test"},
        ) as client,
    ):
        yield client


def scripted_run(llm: ScriptedChatModel) -> ScriptedChatModel:
    """One turn that answers through ``weather_tool``, then a final answer, replayed for every turn after it."""
    return ScriptedChatModel(
        [[tool_call_message("weather_tool", {"city": "Prague"})], [final_answer_message("sunny")]],
        repeat_last=True,
    )


async def post_turn(client: httpx.AsyncClient, text: str, *, streaming: bool) -> dict[str, Any]:
    response = await client.post(
        "/responses",
        json={"model": "agent", "stream": streaming, "input": text, "conversation": CONVERSATION},
    )
    assert response.status_code == 200, response.text
    if not streaming:
        return response.json()
    events = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert events[-1]["type"] == "response.completed", events
    return events[-1]["response"]


def unanswered_tool_calls(memory: Any) -> list[str]:
    """The IDs of assistant tool calls that no matching tool message answers."""
    answered = {str(message.tool_call_id) for message in memory.messages if getattr(message, "role", "") == "tool"}
    return [
        str(content.id)
        for message in memory.messages
        if isinstance(message, AssistantMessage)
        for content in message.get_tool_calls()
        if str(content.id) not in answered
    ]


@pytest.mark.parametrize("streaming", [True, False])
async def test_a_conversation_stores_no_tool_call_that_nothing_answers(streaming: bool) -> None:
    llm = scripted_run(ScriptedChatModel([]))
    memory_manager = UnlimitedMemoryManager()
    api_ = api(llm, memory_manager)

    async with client_for(api_) as client:
        await post_turn(client, "weather in Prague?", streaming=streaming)

    memory = await memory_manager.get(CONVERSATION)
    assert unanswered_tool_calls(memory) == []


async def test_a_streamed_turn_stores_the_same_conversation_shape_as_an_unstreamed_one() -> None:
    streamed_manager = UnlimitedMemoryManager()
    async with client_for(api(scripted_run(ScriptedChatModel([])), streamed_manager)) as client:
        await post_turn(client, "weather in Prague?", streaming=True)

    unstreamed_manager = UnlimitedMemoryManager()
    async with client_for(api(scripted_run(ScriptedChatModel([])), unstreamed_manager)) as client:
        await post_turn(client, "weather in Prague?", streaming=False)

    streamed = await streamed_manager.get(CONVERSATION)
    unstreamed = await unstreamed_manager.get(CONVERSATION)
    assert [message.role for message in streamed.messages] == [message.role for message in unstreamed.messages]
    assert [getattr(message, "text", "") for message in streamed.messages] == [
        getattr(message, "text", "") for message in unstreamed.messages
    ]


async def test_the_turn_after_a_streamed_tool_turn_keeps_both_turns_in_history() -> None:
    memory_manager = UnlimitedMemoryManager()
    async with client_for(api(scripted_run(ScriptedChatModel([])), memory_manager)) as client:
        await post_turn(client, "weather in Prague?", streaming=True)
        await post_turn(client, "and tomorrow?", streaming=True)

    memory = await memory_manager.get(CONVERSATION)
    assert unanswered_tool_calls(memory) == []
    assert [message.text for message in memory.messages if message.role == "user"] == [
        "weather in Prague?",
        "and tomorrow?",
    ]
    assert [message.text for message in memory.messages if message.role == "assistant"] == ["sunny", "sunny"]


async def test_the_streamed_response_still_reports_the_tool_steps_it_ran() -> None:
    """The steps leave the conversation memory, not the response the caller reads."""
    memory_manager = UnlimitedMemoryManager()
    async with client_for(api(scripted_run(ScriptedChatModel([])), memory_manager)) as client:
        response = await post_turn(client, "weather in Prague?", streaming=True)

    assert [item["name"] for item in response["output"] if item["type"] == "custom_tool_call"] == [
        "tools_call",
        "tools_call",
    ]
    assert "".join(part["text"] for item in response["output"] if item["type"] == "message" for part in item["content"])


async def test_a_streamed_turn_that_answers_without_a_tool_stores_one_assistant_message() -> None:
    llm = ScriptedChatModel([[final_answer_message("hello")], [final_answer_message("hello")]], repeat_last=True)
    memory_manager = UnlimitedMemoryManager()
    async with client_for(api(llm, memory_manager)) as client:
        await post_turn(client, "hi", streaming=True)

    memory = await memory_manager.get(CONVERSATION)
    assert [message.role for message in memory.messages] == ["user", "assistant"]
    assert memory.messages[-1].text == "hello"


async def test_two_conversations_do_not_share_the_tool_steps_they_ran() -> None:
    memory_manager = UnlimitedMemoryManager()
    llm = ScriptedChatModel([[final_answer_message("sunny")]], repeat_last=True)
    api_ = api(llm, memory_manager)

    async with client_for(api_) as client:
        for conversation, text in (("first", "weather in Prague?"), ("second", "weather in Brno?")):
            response = await client.post(
                "/responses",
                json={"model": "agent", "stream": True, "input": text, "conversation": conversation},
            )
            assert response.status_code == 200, response.text

    first = await memory_manager.get("first")
    second = await memory_manager.get("second")
    assert [message.text for message in first.messages if message.role == "user"] == ["weather in Prague?"]
    assert [message.text for message in second.messages if message.role == "user"] == ["weather in Brno?"]
    assert unanswered_tool_calls(first) == []
    assert unanswered_tool_calls(second) == []
