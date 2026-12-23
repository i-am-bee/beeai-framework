# Copyright 2026 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import pytest

from beeai_framework.agents.react import ReActAgent
from beeai_framework.backend import AssistantMessage, ToolMessage
from beeai_framework.memory import UnconstrainedMemory
from tests.agents._scripted import ScriptedChatModel, weather_tool

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


class GraniteChatModel(ScriptedChatModel):
    @property
    def model_id(self) -> str:
        return "granite-local"


async def test_granite_removes_failed_call_and_result_after_the_next_answer() -> None:
    model = GraniteChatModel(
        [
            [AssistantMessage("Thought: check\nTool Name: weather_tool\nTool Input: {}")],
            [AssistantMessage("Thought: done\nFinal Answer: no city")],
        ]
    )
    agent = ReActAgent(llm=model, tools=[weather_tool], memory=UnconstrainedMemory())
    result = await agent.run("forecast", max_iterations=2)

    call, output = model.inputs[1].messages[-2:]
    assert isinstance(call, AssistantMessage)
    assert "Tool Name: weather_tool" in call.text
    assert isinstance(output, ToolMessage)
    assert output.content[0].tool_name == "weather_tool"
    assert "city" in output.content[0].result
    assert call.meta["success"] is False
    assert output.meta["success"] is False
    assert result.memory.messages[:-1] == model.inputs[0].messages
    assert result.memory.messages[-1].text == "no city"


@pytest.mark.parametrize(("model_type", "prefix"), [(GraniteChatModel, "Tool"), (ScriptedChatModel, "Function")])
async def test_react_keeps_successful_tool_messages_after_a_failure(
    model_type: type[ScriptedChatModel], prefix: str
) -> None:
    model = model_type(
        [
            [AssistantMessage(f'Thought: check\n{prefix} Name: weather_tool\n{prefix} Input: {{"city": "Prague"}}')],
            [AssistantMessage(f"Thought: check again\n{prefix} Name: weather_tool\n{prefix} Input: {{}}")],
            [AssistantMessage("Thought: done\nFinal Answer: sunny")],
        ]
    )
    agent = ReActAgent(llm=model, tools=[weather_tool], memory=UnconstrainedMemory())
    result = await agent.run("forecast", max_iterations=3)

    initial = model.inputs[0].messages
    successful = model.inputs[1].messages[len(initial) :]
    assert isinstance(successful[0], AssistantMessage)
    assert "Prague" in successful[0].text
    if prefix == "Tool":
        assert len(successful) == 2
        assert isinstance(successful[1], ToolMessage)
        assert successful[1].content[0].result == "sunny in Prague"
    else:
        assert len(successful) == 1
        assert "Function Output: sunny in Prague" in successful[0].text
    assert all(message.meta["success"] is True for message in successful)
    failed = model.inputs[2].messages[len(model.inputs[1].messages) :]
    assert [type(message) for message in failed] == [type(message) for message in successful]
    assert all(message.meta["success"] is False for message in failed)
    assert result.memory.messages[:-1] == model.inputs[1].messages
    assert result.memory.messages[-1].text == "sunny"
