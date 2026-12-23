# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import pytest

from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.agents.tool_calling import ToolCallingAgent
from beeai_framework.backend import AssistantMessage, UserMessage
from beeai_framework.errors import FrameworkError
from beeai_framework.memory import TokenMemory
from beeai_framework.memory.summarize_memory import SummarizeMemory
from beeai_framework.tools import tool
from tests.agents._scripted import ScriptedChatModel, tool_call_message


@tool
def fetch(page: str) -> str:
    """Fetch a page."""
    return "x" * 12_000


HISTORY = [UserMessage("my name is Ann"), AssistantMessage("Hello Ann")]


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("agent_cls", [RequirementAgent, ToolCallingAgent])
async def test_a_turn_that_cannot_be_saved_keeps_the_earlier_history(
    agent_cls: type[RequirementAgent] | type[ToolCallingAgent],
) -> None:
    memory = TokenMemory(max_tokens=2000)  # the tool result alone is over the limit
    await memory.add_many(HISTORY)
    llm = ScriptedChatModel(
        [
            [tool_call_message("fetch", {"page": "1"}, call_id="call_1")],
            [tool_call_message("final_answer", {"response": "done"}, call_id="call_2")],
        ]
    )

    with pytest.raises(FrameworkError, match="cannot fit"):
        await agent_cls(llm=llm, tools=[fetch], memory=memory).run("summarize the page")

    assert memory.messages == HISTORY


@pytest.mark.asyncio
@pytest.mark.unit
async def test_a_failed_summary_keeps_the_earlier_history() -> None:
    summarizer = ScriptedChatModel([[AssistantMessage("The user is Ann.")]])  # the second summary fails
    memory = SummarizeMemory(summarizer)
    await memory.add(UserMessage("my name is Ann"))
    llm = ScriptedChatModel([[tool_call_message("final_answer", {"response": "Hi"}, call_id="call_1")]])

    with pytest.raises(FrameworkError):
        await RequirementAgent(llm=llm, memory=memory).run("hello")

    assert [message.text for message in memory.messages] == ["The user is Ann."]
