# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import pytest

from beeai_framework.agents import AgentError
from beeai_framework.agents.react import ReActAgent, ReActAgentUpdateEvent
from beeai_framework.backend import AssistantMessage
from beeai_framework.emitter import Emitter, EventMeta
from beeai_framework.memory import UnconstrainedMemory
from beeai_framework.parsers.line_prefix import LinePrefixParserError
from tests.agents._scripted import ScriptedChatModel, weather_tool


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_final_answer_is_parsed_once(stream: bool) -> None:
    model = ScriptedChatModel([[AssistantMessage("Thought: done\nFinal Answer: ok")]], repeat_last=True)
    agent = ReActAgent(llm=model, memory=UnconstrainedMemory(), tools=[], stream=stream)

    result = await agent.run("hi", max_iterations=1, max_retries_per_step=1)

    assert result.last_message.text == "ok"
    assert model.call_count == 1
    assert model.inputs[0].stream is stream


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_tool_input_and_final_answer(stream: bool) -> None:
    model = ScriptedChatModel(
        [
            [AssistantMessage('Thought: check\nFunction Name: weather_tool\nFunction Input: {"city": "Paris"}')],
            [AssistantMessage("Thought: done\nFinal Answer: sunny")],
        ]
    )
    agent = ReActAgent(llm=model, memory=UnconstrainedMemory(), tools=[weather_tool], stream=stream)

    result = await agent.run("Weather in Paris?", max_iterations=2)

    assert result.iterations[0].state.tool_input == {"city": "Paris"}
    assert result.iterations[0].state.tool_output == "sunny in Paris"
    assert result.last_message.text == "sunny"
    assert model.call_count == 2
    assert all(request.stream is stream for request in model.inputs)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_made_up_answer_after_tool_call_is_not_emitted() -> None:
    model = ScriptedChatModel(
        [
            [
                AssistantMessage(
                    'Thought: check\nFunction Name: weather_tool\nFunction Input: {"city": "Paris"}\n'
                    "Function Output: rainy\nFinal Answer: rainy"
                )
            ],
            [AssistantMessage("Thought: done\nFinal Answer: sunny")],
        ]
    )
    agent = ReActAgent(llm=model, memory=UnconstrainedMemory(), tools=[weather_tool], stream=False)
    answers: list[str] = []

    def on_update(data: ReActAgentUpdateEvent, event: EventMeta) -> None:
        if data.update.key == "final_answer":
            answers.append(data.update.value)

    def observe(emitter: Emitter) -> None:
        emitter.on("update", on_update)
        emitter.on("partial_update", on_update)

    result = await agent.run("Weather in Paris?", max_iterations=2).observe(observe)

    assert result.iterations[0].state.tool_output == "sunny in Paris"
    assert result.last_message.text == "sunny"
    assert set(answers) == {"sunny"}
    assert model.call_count == 2


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_incomplete_response_exhausts_retries(stream: bool) -> None:
    model = ScriptedChatModel([[AssistantMessage("Thought: unfinished")]], repeat_last=True)
    agent = ReActAgent(llm=model, memory=UnconstrainedMemory(), tools=[], stream=stream)

    with pytest.raises(LinePrefixParserError) as exc:
        await agent.run("hi", max_retries_per_step=1)

    assert exc.value.reason == LinePrefixParserError.Reason.NotEndNode
    assert model.call_count == 2


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_zero_total_max_retries_stops_on_first_parse_error(stream: bool) -> None:
    model = ScriptedChatModel([[AssistantMessage("Thought: unfinished")]], repeat_last=True)
    agent = ReActAgent(llm=model, memory=UnconstrainedMemory(), tools=[], stream=stream)

    with pytest.raises(AgentError, match="Maximal amount of global retries"):
        await agent.run("hi", total_max_retries=0, max_retries_per_step=1)

    assert model.call_count == 1


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_zero_max_retries_per_step_stops_on_first_parse_error(stream: bool) -> None:
    model = ScriptedChatModel([[AssistantMessage("Thought: unfinished")]], repeat_last=True)
    agent = ReActAgent(llm=model, memory=UnconstrainedMemory(), tools=[], stream=stream)

    with pytest.raises(LinePrefixParserError) as exc:
        await agent.run("hi", max_retries_per_step=0)

    assert exc.value.reason == LinePrefixParserError.Reason.NotEndNode
    assert model.call_count == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_streaming_is_enabled_by_default() -> None:
    model = ScriptedChatModel([[AssistantMessage("Final Answer: ok")]])
    agent = ReActAgent(llm=model, memory=UnconstrainedMemory(), tools=[])

    await agent.run("hi")

    assert model.inputs[0].stream is True
