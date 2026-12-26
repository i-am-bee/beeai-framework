# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import pytest
from pydantic import BaseModel

from beeai_framework.workflows import Workflow, WorkflowRunOptions

"""
Unit Tests
"""


@pytest.mark.unit
@pytest.mark.asyncio
async def test_workflow_nav() -> None:
    # State
    class State(BaseModel):
        hops: int
        seq: list[str]

    # Steps
    async def first(state: State) -> str:
        state.seq.append("first")
        state.hops += 1
        if state.hops < 5:
            return Workflow.SELF
        else:
            return Workflow.NEXT

    def second(state: State) -> str:
        state.seq.append("second")
        if state.hops < 6:
            state.hops += 1
            return Workflow.SELF
        elif state.hops < 10:
            return Workflow.PREV

        return Workflow.END

    workflow: Workflow[State] = Workflow(schema=State)
    workflow.add_step("first", first)
    workflow.add_step("second", second)
    response = await workflow.run(State(hops=0, seq=[]))
    assert response.state.hops == 10


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["first", "default", "override", "override_model", "next", "prev", "explicit"])
async def test_workflow_runs_step_named_zero(entry: str) -> None:
    class State(BaseModel):
        visited: list[str]

    def zero(state: State) -> str:
        state.visited.append("zero")
        return Workflow.END

    def other(state: State) -> int | str:
        state.visited.append("other")
        if entry == "next":
            return Workflow.NEXT
        if entry == "prev":
            return Workflow.PREV
        if entry == "explicit":
            return 0
        return Workflow.END

    workflow: Workflow[State, int] = Workflow(schema=State)
    if entry in {"first", "prev"}:
        workflow.add_step(0, zero).add_step(1, other)
    else:
        workflow.add_step(1, other).add_step(0, zero)

    if entry == "default":
        workflow.set_start(0)
    elif entry in {"prev", "override", "override_model"}:
        workflow.set_start(1)
    options: dict[str, int] | WorkflowRunOptions[int] | None = None
    if entry == "override":
        options = {"start": 0}
    elif entry == "override_model":
        options = WorkflowRunOptions[int](start=0)

    response = await workflow.run(State(visited=[]), options)

    expected = ["other", "zero"] if entry in {"next", "prev", "explicit"} else ["zero"]
    assert response.state.visited == expected
    assert response.steps[-1].name == 0
