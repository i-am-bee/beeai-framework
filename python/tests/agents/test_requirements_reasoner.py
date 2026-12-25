# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0
from functools import cached_property

import pytest

from beeai_framework.agents.requirement.requirements.requirement import Requirement, Rule, requirement
from beeai_framework.agents.requirement.types import RequirementAgentRunState
from beeai_framework.agents.requirement.utils._llm import RequirementsReasoner
from beeai_framework.agents.requirement.utils._tool import FinalAnswerTool
from beeai_framework.context import RunContext
from beeai_framework.emitter import Emitter
from beeai_framework.memory.unconstrained_memory import UnconstrainedMemory
from beeai_framework.tools import tool


@tool()
def alpha_tool() -> str:
    """Dummy tool used for tests."""

    return "alpha"


@tool()
def beta_tool() -> str:
    """Dummy tool used for tests."""

    return "beta"


# pyrefly: ignore [bad-argument-type]
@requirement(name="allow-alpha", targets=["alpha_tool"])
def allow_alpha_requirement(state: RequirementAgentRunState, ctx: RunContext) -> list[Rule]:
    return [Rule(target="alpha_tool", allowed=True)]


# pyrefly: ignore [bad-argument-type]
@requirement(name="hide-beta", targets=["beta_tool"])
def hide_beta_requirement(state: RequirementAgentRunState, ctx: RunContext) -> list[Rule]:
    return [Rule(target="beta_tool", allowed=False, hidden=True)]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_hidden_tool_does_not_disable_other_tools() -> None:
    state = RequirementAgentRunState(
        answer=None,
        result=None,
        memory=UnconstrainedMemory(),
        iteration=0,
        steps=[],
    )

    class RunContextInstance:
        @cached_property
        def emitter(self) -> Emitter:
            return Emitter.root().child()

    reasoner = RequirementsReasoner(
        tools=[alpha_tool, beta_tool],
        final_answer=FinalAnswerTool(expected_output=None, state=state),
        context=RunContext(instance=RunContextInstance(), signal=None),
    )

    await reasoner.update([allow_alpha_requirement, hide_beta_requirement])
    request = await reasoner.create_request(state, force_tool_call=False)

    assert alpha_tool in request.allowed_tools
    assert beta_tool not in request.allowed_tools
    assert reasoner.final_answer in request.allowed_tools
    assert beta_tool in request.hidden_tools


def _make_requirement(name: str, priority: int, rule: Rule) -> Requirement[RequirementAgentRunState]:
    # pyrefly: ignore [bad-argument-type]
    @requirement(name=name, targets=[rule.target])
    def _requirement(state: RequirementAgentRunState, ctx: RunContext) -> list[Rule]:
        return [rule]

    _requirement.priority = priority
    return _requirement


async def _forced_tool_choice(requirements: list[Requirement[RequirementAgentRunState]]) -> object:
    state = RequirementAgentRunState(
        answer=None,
        result=None,
        memory=UnconstrainedMemory(),
        iteration=0,
        steps=[],
    )

    class RunContextInstance:
        @cached_property
        def emitter(self) -> Emitter:
            return Emitter.root().child()

    reasoner = RequirementsReasoner(
        tools=[alpha_tool, beta_tool],
        final_answer=FinalAnswerTool(expected_output=None, state=state),
        context=RunContext(instance=RunContextInstance(), signal=None),
    )
    await reasoner.update(requirements)
    request = await reasoner.create_request(state, force_tool_call=False)
    return request.tool_choice


@pytest.mark.asyncio
@pytest.mark.unit
async def test_forced_priority_ignores_non_forced_rules() -> None:
    # Alpha has a priority-100 non-forced rule and a priority-10 forced rule;
    # beta is forced at priority 50, so beta must win.
    requirements = [
        _make_requirement("allow-alpha-high", 100, Rule(target="alpha_tool", allowed=True)),
        _make_requirement("force-alpha-low", 10, Rule(target="alpha_tool", forced=True)),
        _make_requirement("force-beta", 50, Rule(target="beta_tool", forced=True)),
    ]

    assert await _forced_tool_choice(requirements) is beta_tool


@pytest.mark.asyncio
@pytest.mark.unit
async def test_forced_priority_uses_highest_forced_rule() -> None:
    # The highest forced rule for a tool still counts: alpha forced at 60
    # beats beta forced at 50, despite alpha's priority-100 non-forced rule.
    requirements = [
        _make_requirement("allow-alpha-high-2", 100, Rule(target="alpha_tool", allowed=True)),
        _make_requirement("force-alpha-60", 60, Rule(target="alpha_tool", forced=True)),
        _make_requirement("force-beta-50", 50, Rule(target="beta_tool", forced=True)),
    ]

    assert await _forced_tool_choice(requirements) is alpha_tool


@pytest.mark.asyncio
@pytest.mark.unit
async def test_forced_priority_with_all_negative_priorities() -> None:
    # All forced priorities are negative: beta forced at -5 must still beat
    # alpha forced at -10 (no 0 floor flattening both to a tie). The priority
    # setter rejects values <= 0, so set the backing field directly to
    # exercise the reasoner's comparison in isolation.
    alpha_requirement = _make_requirement("force-alpha-negative", 10, Rule(target="alpha_tool", forced=True))
    alpha_requirement._priority = -10
    beta_requirement = _make_requirement("force-beta-negative", 5, Rule(target="beta_tool", forced=True))
    beta_requirement._priority = -5
    requirements = [alpha_requirement, beta_requirement]

    assert await _forced_tool_choice(requirements) is beta_tool


@pytest.mark.asyncio
@pytest.mark.unit
async def test_forbidden_tool_is_not_forced() -> None:
    # Forbidden overrides forced: beta is forced at 50 but also forbidden,
    # so alpha forced at 10 wins.
    requirements = [
        _make_requirement("force-alpha-10", 10, Rule(target="alpha_tool", forced=True)),
        _make_requirement("force-beta-forbidden", 50, Rule(target="beta_tool", forced=True)),
        _make_requirement("forbid-beta", 1, Rule(target="beta_tool", allowed=False)),
    ]

    assert await _forced_tool_choice(requirements) is alpha_tool
