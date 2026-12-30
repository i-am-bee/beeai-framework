# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import pytest

from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.agents.requirement.requirements.conditional import ConditionalRequirement
from beeai_framework.backend import AssistantMessage
from beeai_framework.backend.errors import ChatModelToolCallError
from beeai_framework.tools import tool
from tests.agents._scripted import ScriptedChatModel, final_answer_message, tool_call_message


@tool()
def hello() -> str:
    """Say hello."""

    return "hello"


@tool()
def secret() -> str:
    """A tool that requirements can withhold."""

    return "secret"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_unknown_tool_call_is_not_returned_as_the_final_answer() -> None:
    llm = ScriptedChatModel([[tool_call_message("missing_tool", {}, call_id="call_missing")]], repeat_last=True)
    agent = RequirementAgent(llm=llm, tools=[hello])

    with pytest.raises(ChatModelToolCallError, match="missing_tool"):
        await agent.run("go")


@pytest.mark.asyncio
@pytest.mark.unit
async def test_disallowed_tool_call_is_not_returned_as_the_final_answer() -> None:
    llm = ScriptedChatModel([[tool_call_message("secret", {}, call_id="call_secret")]], repeat_last=True)
    agent = RequirementAgent(
        llm=llm,
        tools=[hello, secret],
        requirements=[ConditionalRequirement(secret, max_invocations=0)],
    )

    with pytest.raises(ChatModelToolCallError, match="secret"):
        await agent.run("go")


@pytest.mark.asyncio
@pytest.mark.unit
async def test_plain_text_reply_is_still_accepted_as_the_final_answer() -> None:
    llm = ScriptedChatModel([[AssistantMessage("plain text answer")]], repeat_last=True)
    agent = RequirementAgent(llm=llm, tools=[hello])

    response = await agent.run("go")

    assert response.last_message.text == "plain text answer"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_agent_that_cannot_stop_yet_recovers_from_rejected_tool_calls() -> None:
    llm = ScriptedChatModel(
        [
            # one more than the retries of a single step
            *[[tool_call_message("missing_tool", {}, call_id="call_missing")] for _ in range(4)],
            [tool_call_message("hello", {}, call_id="call_hello")],
            [tool_call_message("secret", {}, call_id="call_secret")],
            [final_answer_message("done")],
        ]
    )
    agent = RequirementAgent(
        llm=llm,
        tools=[hello, secret],
        requirements=[
            ConditionalRequirement(hello, min_invocations=1),
            ConditionalRequirement(secret, min_invocations=1),
        ],
    )

    response = await agent.run("go")

    assert response.last_message.text == "done"
