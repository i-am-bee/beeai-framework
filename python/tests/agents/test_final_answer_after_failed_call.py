# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Any

import pytest

from beeai_framework.agents import BaseAgent
from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.agents.requirement.requirements.ask_permission import AskPermissionRequirement
from beeai_framework.agents.tool_calling import ToolCallingAgent
from beeai_framework.backend import AssistantMessage, MessageToolCallContent, ToolMessage
from beeai_framework.tools import ToolError, tool
from tests.agents._scripted import ScriptedChatModel, final_answer_message

sent: list[str] = []


@tool()
def send_email(to: str) -> str:
    """Send an email."""

    if to == "broken":
        raise ToolError("The mail server is down.")
    sent.append(to)
    return "ok"


def _calls(*calls: tuple[str, dict[str, Any]]) -> AssistantMessage:
    return AssistantMessage(
        [
            MessageToolCallContent(id=f"call_{index}", tool_name=name, args=json.dumps(args))
            for index, (name, args) in enumerate(calls)
        ]
    )


EMAIL = ("send_email", {"to": "ann"})
BROKEN_EMAIL = ("send_email", {"to": "broken"})
ANSWER = ("final_answer", {"response": "The email was sent."})


async def _run(agent_cls: type[BaseAgent[Any]], message: AssistantMessage, **kwargs: Any) -> tuple[str, list[Any]]:
    sent.clear()
    llm = ScriptedChatModel([[message], [final_answer_message("The email could not be sent.")]])
    llm.allow_parallel_tool_calls = True
    agent = agent_cls(llm=llm, tools=[send_email], **kwargs)  # type: ignore[call-arg]
    result = await agent.run("Send Ann an email.")

    second_request = llm.inputs[1].messages if llm.call_count > 1 else []
    results = [r for m in second_request if isinstance(m, ToolMessage) for r in m.get_tool_results()]
    return result.last_message.text, results


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("agent_cls", [RequirementAgent, ToolCallingAgent])
@pytest.mark.parametrize(
    "calls",
    [[BROKEN_EMAIL, ANSWER], [ANSWER, BROKEN_EMAIL], [EMAIL, BROKEN_EMAIL, ANSWER]],
    ids=["failed-first", "failed-last", "one-of-two-failed"],
)
async def test_answer_next_to_a_failed_call_is_refused(
    agent_cls: type[BaseAgent[Any]], calls: list[tuple[str, dict[str, Any]]]
) -> None:
    answer, results = await _run(agent_cls, _calls(*calls))

    assert answer == "The email could not be sent."
    # Every call has a result, because chat APIs reject a call without one.
    assert [r.tool_call_id for r in results] == [f"call_{index}" for index in range(len(calls))]
    refused = next(r for r in results if r.tool_name == "final_answer")
    assert "answer again" in refused.result


@pytest.mark.asyncio
@pytest.mark.unit
async def test_answer_next_to_a_denied_call_is_refused() -> None:
    answer, results = await _run(
        RequirementAgent,
        _calls(EMAIL, ANSWER),
        requirements=[AskPermissionRequirement(send_email, handler=lambda _tool, _input: False)],
    )

    assert sent == []
    assert answer == "The email could not be sent."
    assert [r.tool_call_id for r in results] == ["call_0", "call_1"]


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("agent_cls", [RequirementAgent, ToolCallingAgent])
@pytest.mark.parametrize("calls", [[EMAIL, ANSWER], [ANSWER, EMAIL]], ids=["answer-last", "answer-first"])
async def test_answer_next_to_successful_calls_is_kept(
    agent_cls: type[BaseAgent[Any]], calls: list[tuple[str, dict[str, Any]]]
) -> None:
    answer, _ = await _run(agent_cls, _calls(*calls))

    assert sent == ["ann"]
    assert answer == "The email was sent."
