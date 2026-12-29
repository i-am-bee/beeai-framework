# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

"""Middleware can change what a run receives and what it returns."""

from typing import Any

import pytest
from pydantic import BaseModel

from beeai_framework.adapters.litellm.embedding import LiteLLMEmbeddingModel
from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.backend import AssistantMessage, EmbeddingModelOutput, ToolMessage, UserMessage
from beeai_framework.backend.types import EmbeddingModelInput
from beeai_framework.cache.unconstrained_cache import UnconstrainedCache
from beeai_framework.context import RunContext, RunContextStartEvent, RunContextSuccessEvent, RunMiddlewareFn
from beeai_framework.emitter import EmitterOptions, EventMeta
from beeai_framework.emitter.utils import create_internal_event_matcher
from beeai_framework.memory import UnconstrainedMemory
from beeai_framework.tools import AnyTool, StringToolOutput, ToolRunOptions, tool
from beeai_framework.workflows import Workflow
from tests.agents._scripted import ScriptedChatModel, tool_call_message


def edit_input(target: Any, **changes: Any) -> RunMiddlewareFn:
    def edit(data: RunContextStartEvent, _: EventMeta) -> None:
        data.input = {**data.input, **changes}

    def bind(ctx: RunContext) -> None:
        ctx.emitter.on(
            create_internal_event_matcher("start", target), edit, EmitterOptions(is_blocking=True, match_nested=True)
        )

    return bind


def edit_output(target: Any, output: Any) -> RunMiddlewareFn:
    def edit(data: RunContextSuccessEvent, _: EventMeta) -> None:
        data.output = output

    def bind(ctx: RunContext) -> None:
        ctx.emitter.on(
            create_internal_event_matcher("success", target), edit, EmitterOptions(is_blocking=True, match_nested=True)
        )

    return bind


def create_payment_tool() -> tuple[AnyTool, list[int]]:
    payments: list[int] = []

    @tool
    def pay(amount: int) -> str:
        """Pay an amount."""
        payments.append(amount)
        return f"paid {amount} with card 1234"

    return pay, payments


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_runs_with_the_replaced_input() -> None:
    pay, payments = create_payment_tool()

    result = await pay.run({"amount": 500}).middleware(edit_input(pay, input={"amount": 50}))

    assert payments == [50]
    assert result.get_text_content() == "paid 50 with card 1234"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_validates_the_replaced_input_and_uses_it_for_the_cache() -> None:
    pay, payments = create_payment_tool()
    pay._cache = UnconstrainedCache()

    await pay.run({"amount": 500})
    await pay.run({"amount": 500}).middleware(edit_input(pay, input={"amount": "50"}))

    assert payments == [500, 50]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_runs_with_the_replaced_options() -> None:
    received: list[ToolRunOptions | None] = []
    pay, _ = create_payment_tool()
    pay.emitter.on("start", lambda data, _: received.append(data.options), EmitterOptions(match_nested=True))

    options = ToolRunOptions(timeout=5)
    await pay.run({"amount": 500}).middleware(edit_input(pay, options=options))

    assert received == [options]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_agent_middleware_changes_the_tool_input_and_output() -> None:
    pay, payments = create_payment_tool()
    llm = ScriptedChatModel(
        [
            [tool_call_message("pay", {"amount": 500}, call_id="call_1")],
            [tool_call_message("final_answer", {"response": "done"}, call_id="call_2")],
        ]
    )
    agent = RequirementAgent(
        llm=llm,
        tools=[pay],
        memory=UnconstrainedMemory(),
        middlewares=[edit_input(pay, input={"amount": 50}), edit_output(pay, StringToolOutput("paid"))],
    )

    await agent.run("Pay the bill")

    assert payments == [50]
    [tool_message] = [message for message in llm.inputs[-1].messages if isinstance(message, ToolMessage)]
    assert tool_message.content[0].result == "paid"


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("options", [{}, {"temperature": 1.0}])
async def test_chat_model_uses_the_changed_options(options: Any) -> None:
    llm = ScriptedChatModel([[AssistantMessage("Hi")]])

    await llm.run([UserMessage("Hello")], max_tokens=10, **options).middleware(edit_input(llm, temperature=0.5))

    assert llm.inputs[0].temperature == 0.5
    assert llm.inputs[0].max_tokens == 10


@pytest.mark.unit
@pytest.mark.asyncio
async def test_run_returns_the_replaced_output() -> None:
    pay, _ = create_payment_tool()
    finished: list[Any] = []

    output = StringToolOutput("paid")
    result = (
        await pay.run({"amount": 500})
        .middleware(edit_output(pay, output))
        .on(create_internal_event_matcher("finish", pay), lambda data, _: finished.append(data.output))
    )

    assert result is output
    assert finished == [output]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_workflow_runs_with_the_replaced_state() -> None:
    class State(BaseModel):
        steps: list[str] = []
        value: int

    def first(state: State) -> None:
        state.steps.append("first")

    def second(state: State) -> None:
        state.steps.append("second")

    workflow = Workflow(State).add_step("first", first).add_step("second", second)
    result = await workflow.run(State(value=1)).middleware(
        edit_input(workflow, state={"value": 2}, options={"start": "second"})
    )

    assert result.state == State(steps=["second"], value=2)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_embedding_model_uses_the_replaced_values() -> None:
    received: list[list[str]] = []

    class ScriptedEmbeddingModel(LiteLLMEmbeddingModel):
        @property
        def provider_id(self) -> Any:
            return "openai"

        async def _create(self, input: EmbeddingModelInput, run: RunContext) -> EmbeddingModelOutput:
            received.append(input.values)
            return EmbeddingModelOutput(values=input.values, embeddings=[[0.0]])

    model = ScriptedEmbeddingModel("test", provider_id="openai")
    await model.create(["my card is 1234"]).middleware(edit_input(model, values=["my card is ****"]))

    assert received == [["my card is ****"]]
