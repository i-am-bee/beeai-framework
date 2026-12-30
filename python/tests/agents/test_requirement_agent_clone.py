# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import pytest

from beeai_framework.agents.requirement.agent import RequirementAgent
from beeai_framework.agents.requirement.requirements.ask_permission import AskPermissionRequirement
from beeai_framework.agents.requirement.requirements.conditional import ConditionalRequirement
from beeai_framework.agents.requirement.requirements.requirement import Requirement, Rule, run_with_context
from beeai_framework.agents.requirement.types import RequirementAgentRunState
from beeai_framework.backend import AssistantMessage
from beeai_framework.context import RunContext
from beeai_framework.tools import AnyTool
from beeai_framework.tools.think import ThinkTool
from tests.agents._scripted import ScriptedChatModel, final_answer_message, tool_call_message, weather_tool


@pytest.mark.asyncio
@pytest.mark.unit
async def test_cloning_the_agent_does_not_share_tool_instances() -> None:
    # Each tool owns mutable state (its result cache and middleware chain). A clone must
    # therefore receive independent tool instances via Tool.clone() rather than the very
    # same objects; sharing them lets one agent's cached results and middlewares bleed
    # into the other.
    model = ScriptedChatModel([[AssistantMessage("hi")]], repeat_last=True)
    agent = RequirementAgent(llm=model, tools=[weather_tool])

    clone = await agent.clone()

    assert len(clone._tools) == len(agent._tools)
    assert all(
        cloned_tool is not original_tool for cloned_tool, original_tool in zip(clone._tools, agent._tools, strict=True)
    )


@pytest.mark.asyncio
@pytest.mark.unit
async def test_cloned_agent_reruns_a_class_targeted_requirement() -> None:
    """The cloned requirement must still be able to run against the cloned tools."""
    model = ScriptedChatModel([[final_answer_message("done")]], repeat_last=True)
    agent = RequirementAgent(
        llm=model,
        tools=[ThinkTool()],
        requirements=[ConditionalRequirement(ThinkTool, max_invocations=1)],
    )

    await agent.run("question")
    result = await (await agent.clone()).run("question")

    assert result.last_message.text == "done"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_cloned_agent_runs_a_requirement_that_targets_a_tool_instance() -> None:
    """Agent.clone() replaces the tools, so a requirement that names a tool instance must match its clone."""
    model = ScriptedChatModel(
        [[tool_call_message("weather_tool", {"city": "Prague"})], [final_answer_message("done")]],
        repeat_last=True,
    )
    agent = RequirementAgent(
        llm=model,
        tools=[weather_tool],
        requirements=[ConditionalRequirement(weather_tool, min_invocations=1, max_invocations=1)],
    )

    result = await (await agent.clone()).run("question")

    assert result.last_message.text == "done"
    assert [step.tool.name for step in result.state.steps if step.tool] == ["weather_tool", "final_answer"]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_cloned_agent_asks_permission_for_a_tool_instance() -> None:
    asked: list[str] = []

    def handler(tool: AnyTool, _: dict[str, Any]) -> bool:
        asked.append(tool.name)
        return True

    model = ScriptedChatModel(
        [[tool_call_message("weather_tool", {"city": "Prague"})], [final_answer_message("done")]],
        repeat_last=True,
    )
    agent = RequirementAgent(
        llm=model,
        tools=[weather_tool],
        requirements=[AskPermissionRequirement(weather_tool, handler=handler)],
    )

    result = await (await agent.clone()).run("question")

    assert result.last_message.text == "done"
    assert asked == ["weather_tool"]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_cloned_requirements_can_run() -> None:
    asked: list[str] = []

    def handler(tool: AnyTool, _: dict[str, Any]) -> bool:
        asked.append(tool.name)
        return True

    requirements = [
        await ConditionalRequirement(weather_tool, min_invocations=1, max_invocations=1).clone(),
        await AskPermissionRequirement(weather_tool, handler=handler).clone(),
    ]
    model = ScriptedChatModel(
        [[tool_call_message("weather_tool", {"city": "Prague"})], [final_answer_message("done")]],
        repeat_last=True,
    )
    agent = RequirementAgent(llm=model, tools=[weather_tool], requirements=requirements)

    result = await agent.run("question")

    assert result.last_message.text == "done"
    assert [step.tool.name for step in result.state.steps if step.tool] == ["weather_tool", "final_answer"]
    assert asked == ["weather_tool"]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_cloned_agents_do_not_share_remembered_permission_choices() -> None:
    """Serve adapters clone the agent per request, so one clone's approval must not skip asking on another."""
    asked: list[str] = []

    def handler(tool: AnyTool, _: dict[str, Any]) -> bool:
        asked.append(tool.name)
        return True

    requirement = AskPermissionRequirement(weather_tool, handler=handler, remember_choices=True)
    model = ScriptedChatModel(
        [[tool_call_message("weather_tool", {"city": "Prague"})], [final_answer_message("done")]],
        repeat_last=True,
    )
    agent = RequirementAgent(llm=model, tools=[weather_tool], requirements=[requirement])

    first = await agent.clone()
    second = await agent.clone()

    assert first._requirements[0] is not requirement
    assert second._requirements[0] is not requirement
    assert first._requirements[0] is not second._requirements[0]

    first_result = await first.run("question")
    assert first_result.last_message.text == "done"
    assert asked == ["weather_tool"]
    assert requirement._state == {}

    asked.clear()
    second_result = await second.run("question")
    assert second_result.last_message.text == "done"
    assert asked == ["weather_tool"]
    assert requirement._state == {}


@pytest.mark.asyncio
@pytest.mark.unit
async def test_cloned_custom_requirement_keeps_its_own_attributes() -> None:
    """Custom requirements usually have attributes of their own and do not override clone()."""

    class HideToolRequirement(Requirement[RequirementAgentRunState]):
        name = "hide_tool"

        def __init__(self, target: str) -> None:
            super().__init__()
            self.priority = 20
            self.target = target
            self.runs = 0

        @run_with_context
        # pyrefly: ignore [bad-override]
        async def run(self, state: RequirementAgentRunState, context: RunContext) -> list[Rule]:
            self.runs += 1
            return [Rule(target=self.target, allowed=False, hidden=True)]

    inits: list[Any] = []
    requirement = HideToolRequirement("weather_tool")
    requirement.emitter.on("init", lambda _, event: inits.append(event.creator))
    model = ScriptedChatModel([[final_answer_message("done")]], repeat_last=True)
    agent = RequirementAgent(llm=model, tools=[weather_tool], requirements=[requirement])
    await agent.run("question")
    assert requirement.runs == 1

    clone = await agent.clone()
    result = await clone.run("question")

    assert result.last_message.text == "done"
    cloned_requirement = clone._requirements[0]
    assert isinstance(cloned_requirement, HideToolRequirement)
    assert (cloned_requirement.target, cloned_requirement.priority) == ("weather_tool", 20)
    assert cloned_requirement.runs == 2
    assert requirement.runs == 1
    assert inits == [requirement, cloned_requirement]
