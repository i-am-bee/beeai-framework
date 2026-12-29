# Copyright 2026 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import pytest

from beeai_framework.agents import AgentError
from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.agents.tool_calling import ToolCallingAgent
from beeai_framework.backend import AnyMessage, ChatModelOutput, ToolMessage
from beeai_framework.backend.types import ChatModelInput
from beeai_framework.context import RunContext
from beeai_framework.emitter import Emitter, EventMeta
from beeai_framework.emitter.errors import EmitterError
from beeai_framework.errors import AbortError
from beeai_framework.memory import UnconstrainedMemory
from beeai_framework.runnable import Runnable, RunnableOutput, runnable_entry
from beeai_framework.tools import StringToolOutput, ToolError, ToolRunOptions, tool
from beeai_framework.tools.handoff import HandoffTool
from beeai_framework.tools.types import RetryOptions
from beeai_framework.utils import AbortController
from tests.agents._scripted import ScriptedChatModel, final_answer_message, tool_call_message

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


class SharedChatModel(ScriptedChatModel):
    """Stays the same instance when the agent that uses it is cloned, as a handoff does."""

    async def clone(self) -> "SharedChatModel":
        return self


class FailingChatModel(SharedChatModel):
    async def _create(self, input: ChatModelInput, run: RunContext) -> ChatModelOutput:
        raise RuntimeError("the model is down")


class FailingRunnable(Runnable[RunnableOutput]):
    def __init__(self, error: Exception | None = None) -> None:
        super().__init__()
        self.error = error or RuntimeError("the service is down")
        self.calls = 0

    @property
    def emitter(self) -> Emitter:
        return Emitter.root().child(namespace=["test", "failing"], creator=self)

    @runnable_entry
    async def run(self, input: list[AnyMessage], /, **kwargs: Any) -> RunnableOutput:
        self.calls += 1
        raise self.error


@tool
def pay(invoice: str) -> StringToolOutput:
    """Pays an invoice."""
    return StringToolOutput(f"Invoice {invoice} is paid.")


def make_expert(llm: ScriptedChatModel | None = None) -> RequirementAgent:
    return RequirementAgent(
        llm=llm or FailingChatModel([]), name="expert", description="Writes reports", memory=UnconstrainedMemory()
    )


def make_caller(agent_type: Any, target: Runnable[Any]) -> tuple[Any, SharedChatModel]:
    llm = SharedChatModel(
        [
            [tool_call_message("pay", {"invoice": "7"}, call_id="call_pay")],
            [tool_call_message("expert", {"task": "Write a report"}, call_id="call_expert")],
            [final_answer_message("Invoice 7 is paid, the report failed.")],
        ]
    )
    tools = [pay, HandoffTool(target, name="expert", description="Writes reports")]
    return agent_type(llm=llm, tools=tools, memory=UnconstrainedMemory()), llm


@pytest.mark.parametrize("agent_type", [RequirementAgent, ToolCallingAgent])
@pytest.mark.parametrize(
    ("make_target", "reason"), [(make_expert, "the model is down"), (FailingRunnable, "the service is down")]
)
async def test_the_calling_agent_learns_that_the_target_failed(agent_type: Any, make_target: Any, reason: str) -> None:
    agent, llm = make_caller(agent_type, make_target())

    response = await agent.run("Pay invoice 7 and write a report")

    assert response.last_message.text == "Invoice 7 is paid, the report failed."
    told = llm.inputs[2].messages[-1]
    assert isinstance(told, ToolMessage)
    assert "The 'expert' agent failed." in str(told.content[0].result)
    assert reason in str(told.content[0].result)
    # the next turn still knows about the payment
    results = [msg.content[0].result for msg in agent.memory.messages if isinstance(msg, ToolMessage)]
    assert "Invoice 7 is paid." in results


async def test_an_abort_during_a_handoff_stops_the_calling_agent() -> None:
    controller = AbortController()

    class AbortingChatModel(SharedChatModel):
        async def _create(self, input: ChatModelInput, run: RunContext) -> ChatModelOutput:
            controller.abort("Stopped by the user")
            return await super()._create(input, run)

    expert = make_expert(AbortingChatModel([[final_answer_message("done")]]))
    agent, llm = make_caller(RequirementAgent, expert)

    with pytest.raises(AbortError):
        await agent.run("Pay invoice 7 and write a report", signal=controller.signal)
    assert llm.call_count == 2


async def test_a_middleware_of_the_target_can_still_stop_the_calling_agent() -> None:
    def refuse(_: Any, __: EventMeta) -> None:
        raise PermissionError("The budget is exhausted")

    def middleware(ctx: RunContext) -> None:
        ctx.emitter.on("start", refuse)

    expert = RequirementAgent(
        llm=ScriptedChatModel([[final_answer_message("done")]]),
        name="expert",
        description="Writes reports",
        middlewares=[middleware],
    )
    agent, llm = make_caller(RequirementAgent, expert)

    with pytest.raises(EmitterError):
        await agent.run("Pay invoice 7 and write a report")
    assert llm.call_count == 2


@pytest.mark.parametrize(("error", "calls"), [(AgentError("out of iterations"), 1), (RuntimeError("timeout"), 3)])
async def test_a_failed_handoff_is_repeated_only_if_its_error_allows_it(error: Exception, calls: int) -> None:
    target = FailingRunnable(error)
    options = ToolRunOptions(retry_options=RetryOptions(max_retries=2, factor=0))

    with pytest.raises(ToolError, match="The 'expert' agent failed"):
        await (
            HandoffTool(target, name="expert")
            .run({"task": "Write a report"}, options)
            .context({"state": {"memory": UnconstrainedMemory()}})
        )

    assert target.calls == calls
