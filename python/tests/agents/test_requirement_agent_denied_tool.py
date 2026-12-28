# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import pytest

from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.agents.requirement.requirements.ask_permission import AskPermissionRequirement
from beeai_framework.agents.requirement.requirements.conditional import ConditionalRequirement
from beeai_framework.backend import AnyMessage
from beeai_framework.tools import AnyTool, tool
from tests.agents._scripted import ScriptedChatModel, final_answer_message, tool_call_message

executed: list[str] = []


@tool()
def create_order() -> str:
    """Create an order."""

    executed.append("create_order")
    return "created"


@tool()
def send_email() -> str:
    """Send an email about the order."""

    executed.append("send_email")
    return "sent"


async def _run(
    responses: list[list[AnyMessage]], *requirements: ConditionalRequirement[Any], allow: bool
) -> ScriptedChatModel:
    executed.clear()
    llm = ScriptedChatModel(responses)
    agent = RequirementAgent(
        llm=llm,
        tools=[create_order, send_email],
        requirements=[AskPermissionRequirement(create_order, handler=lambda _tool, _input: allow), *requirements],
    )
    result = await agent.run("Order it.")
    assert result.last_message.text == "Done."
    return llm


def _offered_tools(llm: ScriptedChatModel, call: int) -> list[str]:
    return [tool.name for tool in llm.inputs[call].tools or []]


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("only_success_invocations", [True, False])
@pytest.mark.parametrize("allow", [True, False])
async def test_only_after_requires_the_tool_to_have_run(allow: bool, only_success_invocations: bool) -> None:
    llm = await _run(
        [[tool_call_message("create_order", {})], [final_answer_message("Done.")]],
        ConditionalRequirement(send_email, only_after=create_order, only_success_invocations=only_success_invocations),
        allow=allow,
    )

    assert executed == (["create_order"] if allow else [])
    assert ("send_email" in _offered_tools(llm, 1)) is allow


@pytest.mark.asyncio
@pytest.mark.unit
async def test_a_denied_tool_does_not_trigger_force_after() -> None:
    llm = await _run(
        [[tool_call_message("create_order", {})], [final_answer_message("Done.")]],
        ConditionalRequirement(send_email, only_after=create_order, force_after=create_order),
        allow=False,
    )

    assert executed == []
    assert _offered_tools(llm, 1) == ["create_order", "final_answer"]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_a_denied_tool_does_not_close_only_before() -> None:
    llm = await _run(
        [[tool_call_message("create_order", {})], [final_answer_message("Done.")]],
        ConditionalRequirement(send_email, only_before=create_order),
        allow=False,
    )

    assert "send_email" in _offered_tools(llm, 1)


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("options", [{"force_at_step": 1}, {"min_invocations": 1}])
async def test_a_denied_tool_is_not_requested_again(options: dict[str, int]) -> None:
    """A denied call still counts as a step and an invocation, otherwise the agent would keep asking."""
    llm = await _run(
        [[tool_call_message("create_order", {})], [final_answer_message("Done.")]],
        ConditionalRequirement(create_order, **options),
        allow=False,
    )

    assert executed == []
    assert llm.call_count == 2


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("only_success_invocations", [True, False])
async def test_a_denied_forced_tool_is_not_forced_again(only_success_invocations: bool) -> None:
    """The denied call is the last step, so the tool it was forced after no longer triggers it."""
    asked: list[str] = []

    def deny(tool: AnyTool, _input: dict[str, Any]) -> bool:
        asked.append(tool.name)
        return False

    executed.clear()
    llm = ScriptedChatModel(
        [
            [tool_call_message("create_order", {})],
            [tool_call_message("send_email", {})],
            [final_answer_message("Done.")],
        ]
    )
    agent = RequirementAgent(
        llm=llm,
        tools=[create_order, send_email],
        requirements=[
            AskPermissionRequirement(send_email, handler=deny),
            ConditionalRequirement(
                send_email, force_after=create_order, only_success_invocations=only_success_invocations
            ),
        ],
    )
    result = await agent.run("Order it.")

    assert result.last_message.text == "Done."
    assert executed == ["create_order"]
    assert asked == ["send_email"]
    assert _offered_tools(llm, 1) == ["send_email"]
    assert "final_answer" in _offered_tools(llm, 2)
    assert llm.call_count == 3
