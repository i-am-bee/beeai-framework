# Copyright 2026 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import asyncio
import gc
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

import a2a.client as a2a_client
import a2a.types as a2a_types
import httpx
import pytest
from a2a.server.context import ServerCallContext
from a2a.server.tasks import InMemoryTaskStore
from a2a.utils.errors import A2AError, TaskNotFoundError, UnsupportedOperationError
from starlette.applications import Starlette

import beeai_framework.adapters.a2a.serve.server as a2a_server
from beeai_framework.adapters.a2a.agents import A2AAgent
from beeai_framework.adapters.a2a.serve.executors.base_a2a_executor import BaseA2AExecutor
from beeai_framework.adapters.a2a.serve.server import A2AServer, A2AServerMetadata
from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.agents.requirement.requirements.ask_permission import AskPermissionRequirement
from beeai_framework.backend import AnyMessage, AssistantMessage, MessageToolCallContent, ToolMessage
from beeai_framework.emitter import Emitter
from beeai_framework.errors import FrameworkError
from beeai_framework.memory import UnconstrainedMemory
from beeai_framework.runnable import AnyRunnable, Runnable, RunnableOutput, runnable_entry
from beeai_framework.tools import AnyTool, tool
from beeai_framework.utils.io import io_confirm, io_read
from tests.agents._scripted import ScriptedChatModel, final_answer_message, tool_call_message

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

BASE_URL = "http://testserver"
COMPLETED = a2a_types.TaskState.TASK_STATE_COMPLETED
CANCELED = a2a_types.TaskState.TASK_STATE_CANCELED
FAILED = a2a_types.TaskState.TASK_STATE_FAILED
INPUT_REQUIRED = a2a_types.TaskState.TASK_STATE_INPUT_REQUIRED
WORKING = a2a_types.TaskState.TASK_STATE_WORKING


@pytest.fixture(autouse=True)
def no_console(monkeypatch: pytest.MonkeyPatch) -> None:
    async def read(prompt: str) -> str:
        raise AssertionError(f"The server's console was asked: {prompt}")

    monkeypatch.setattr("beeai_framework.utils.io._default_read", read)


class SharedChatModel(ScriptedChatModel):
    """Keeps its script and inputs when the server clones the agent."""

    async def clone(self) -> "SharedChatModel":
        return self


def make_pay_tool() -> tuple[AnyTool, list[int]]:
    paid: list[int] = []

    @tool
    def pay(amount: int) -> str:
        """Pays an invoice."""
        paid.append(amount)
        return f"paid {amount}"

    return pay, paid


def make_agent(
    pay: AnyTool, responses: list[list[AnyMessage]] | None = None
) -> tuple[RequirementAgent, SharedChatModel]:
    llm = SharedChatModel(responses or [[tool_call_message("pay", {"amount": 500})], [final_answer_message("Done")]])
    llm.allow_parallel_tool_calls = True
    agent = RequirementAgent(
        llm=llm, tools=[pay], requirements=[AskPermissionRequirement([pay])], memory=UnconstrainedMemory()
    )
    return agent, llm


class Served:
    def __init__(self, app: Starlette, handler: Any, client: httpx.AsyncClient, card: a2a_types.AgentCard) -> None:
        self.app = app
        self.handler = handler
        self.client = client
        self.card = card

    @property
    def runs(self) -> list[Any]:
        executor: BaseA2AExecutor[Any] = self.handler.agent_executor
        return executor._runs

    def agent(self) -> A2AAgent:
        return A2AAgent(agent_card=self.card, memory=UnconstrainedMemory())

    async def send(
        self,
        text: str,
        task: a2a_types.Task | None = None,
        message_id: str | None = None,
        *,
        streaming: bool = False,
        user: str = "owner",
    ) -> Any:
        message = a2a_types.Message(
            message_id=message_id or str(uuid4()),
            role=a2a_types.Role.ROLE_USER,
            parts=[a2a_types.Part(text=text)],
            task_id=task.id if task else None,
            context_id=task.context_id if task else None,
        )
        request, context = a2a_types.SendMessageRequest(message=message), ServerCallContext(state={"user": user})
        if not streaming:
            return await self.handler.on_message_send(request, context)
        async for _ in self.handler.on_message_send_stream(request, context):
            pass
        return await self.get(a2a_types.Task(id=message.task_id))

    async def get(self, task: a2a_types.Task) -> a2a_types.Task:
        return await self.handler.on_get_task(a2a_types.GetTaskRequest(id=task.id), ServerCallContext())


@asynccontextmanager
async def serve(monkeypatch: pytest.MonkeyPatch, runnable: AnyRunnable, **metadata: Any) -> AsyncIterator[Served]:
    apps: list[Starlette] = []
    handlers: list[Any] = []
    create_app = A2AServer._create_app

    def capture(self: A2AServer, card: Any, handler: Any, routes: Any) -> Starlette:
        handlers.append(handler)
        return create_app(self, card, handler, routes)

    monkeypatch.setattr(A2AServer, "_create_app", capture)
    monkeypatch.setattr(a2a_server.uvicorn, "run", lambda app, **_: apps.append(app))
    A2AServer().register(runnable, **A2AServerMetadata(url=BASE_URL, **metadata)).serve()
    async with (
        apps[0].router.lifespan_context(apps[0]),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=apps[0]), base_url=BASE_URL) as client,
    ):
        card = await a2a_client.A2ACardResolver(client, BASE_URL).get_agent_card()
        yield Served(apps[0], handlers[0], client, card)


def text_of(task: a2a_types.Task) -> str:
    return "\n".join(part.text for part in task.status.message.parts)


@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("send_trajectory", [True, False])
@pytest.mark.parametrize("answer", ["yes", " Yes. ", "TRUE", "y"])
async def test_client_approves_the_tool(
    answer: str, send_trajectory: bool, streaming: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    pay, paid = make_pay_tool()
    async with serve(monkeypatch, make_agent(pay)[0], send_trajectory=send_trajectory) as served:
        client = served.agent()
        question = await client.run("Pay the invoice", httpx_client=served.client, streaming=streaming)
        assert "The agent wants to use the pay tool." in question.last_message.text
        assert "500" in question.last_message.text
        assert paid == []

        response = await client.run(answer, httpx_client=served.client, streaming=streaming)
        assert response.last_message.text == "Done"
        assert paid == [500]
        assert served.runs == []


@pytest.mark.parametrize("answer", ["no", "No!", "false", "n"])
async def test_client_refuses_the_tool(answer: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pay, paid = make_pay_tool()
    agent, llm = make_agent(pay)
    async with serve(monkeypatch, agent) as served:
        task = await served.send("Pay the invoice")
        assert task.status.state == INPUT_REQUIRED
        task = await served.send(answer, task)

    assert (task.status.state, text_of(task)) == (COMPLETED, "Done")
    assert paid == []
    results = [message for message in llm.inputs[-1].messages if isinstance(message, ToolMessage)]
    assert "This tool is not allowed to be used." in str(results[-1].content[0].result)


@pytest.mark.parametrize("answer", ["What is this for?", "yes, but only 10", "yesterday", "", "not sure"])
async def test_unclear_answer_is_asked_again(answer: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pay, paid = make_pay_tool()
    async with serve(monkeypatch, make_agent(pay)[0]) as served:
        first = await served.send("Pay the invoice")
        second = await served.send(answer, first)
        assert second.status.state == INPUT_REQUIRED
        assert text_of(second) == text_of(first)
        assert paid == []

        last = await served.send("yes", second)
        assert last.status.state == COMPLETED
        assert paid == [500]
        # the whole exchange can be read back from the task
        history = [message.parts[0].text for message in last.history if message.role == a2a_types.Role.ROLE_USER]
        assert history == ["Pay the invoice", answer, "yes"]


async def test_parallel_tools_are_asked_one_by_one(monkeypatch: pytest.MonkeyPatch) -> None:
    pay, paid = make_pay_tool()
    calls = AssistantMessage(
        [MessageToolCallContent(id=f"call_{n}", tool_name="pay", args=f'{{"amount": {n}}}') for n in (1, 2, 3)]
    )
    async with serve(monkeypatch, make_agent(pay, [[calls], [final_answer_message("Done")]])[0]) as served:
        task = await served.send("Pay the invoices")
        expected = []
        for answer in ("yes", "no", "yes"):
            assert task.status.state == INPUT_REQUIRED
            amount = next(n for n in (1, 2, 3) if f'"amount": {n}' in text_of(task))
            expected += [amount] if answer == "yes" else []
            task = await served.send(answer, task)

    assert task.status.state == COMPLETED
    assert sorted(paid) == sorted(expected)
    assert len(paid) == 2


async def test_repeated_answer_does_not_approve_the_next_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    pay, paid = make_pay_tool()
    responses: list[list[AnyMessage]] = [
        [tool_call_message("pay", {"amount": 1})],
        [tool_call_message("pay", {"amount": 2})],
        [final_answer_message("Done")],
    ]
    async with serve(monkeypatch, make_agent(pay, responses)[0]) as served:
        task = await served.send("Pay the invoices")
        # e.g. the client did not get the response and sends the same message once more
        for _ in range(3):
            task = await served.send("yes", task, message_id="answer")
            assert task.status.state == INPUT_REQUIRED
            assert '"amount": 2' in text_of(task)
        assert paid == [1]

        task = await served.send("yes", task)
        assert task.status.state == COMPLETED
        assert paid == [1, 2]


async def test_task_is_working_after_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    @tool
    async def pay(amount: int) -> str:
        """Pays an invoice."""
        started.set()
        await release.wait()
        return "paid"

    async with serve(monkeypatch, make_agent(pay)[0], send_trajectory=False) as served:
        task = await served.send("Pay the invoice")
        assert (await served.get(task)).status.state == INPUT_REQUIRED
        answer = asyncio.create_task(served.send("yes", task))
        await started.wait()
        assert (await served.get(task)).status.state == WORKING
        release.set()
        assert (await answer).status.state == COMPLETED


async def test_cancel_while_waiting_for_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    pay, paid = make_pay_tool()
    agent, llm = make_agent(pay)
    async with serve(monkeypatch, agent) as served:
        task = await served.send("Pay the invoice")
        canceled = await served.handler.on_cancel_task(a2a_types.CancelTaskRequest(id=task.id), ServerCallContext())
        assert canceled.status.state == CANCELED
        await asyncio.sleep(0.01)
        assert served.runs == []
        with pytest.raises(A2AError, match="TASK_STATE_CANCELED"):
            await served.send("yes", task)

        assert (await served.get(task)).status.state == CANCELED
        assert paid == []
        assert llm.call_count == 1


async def test_unanswered_question_fails_the_task(monkeypatch: pytest.MonkeyPatch) -> None:
    pay, paid = make_pay_tool()
    agent, llm = make_agent(pay)
    async with serve(monkeypatch, agent, input_timeout=0.02) as served:
        task = await served.send("Pay the invoice")
        assert task.status.state == INPUT_REQUIRED
        await asyncio.sleep(0.1)

        task = await served.get(task)
        assert task.status.state == FAILED
        assert text_of(task) == "The run was stopped, no answer was received within 0.02 seconds."
        with pytest.raises(A2AError, match="TASK_STATE_FAILED"):
            await served.send("yes", task)
        assert served.runs == []
        assert paid == []
        assert llm.call_count == 1


async def test_input_timeout_covers_only_the_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    @tool
    async def pay(amount: int) -> str:
        """Pays an invoice."""
        await asyncio.sleep(0.15)
        return "paid"

    async with serve(monkeypatch, make_agent(pay)[0], input_timeout=0.05) as served:
        task = await served.send("Pay the invoice")
        assert (await served.send("yes", task)).status.state == COMPLETED


@pytest.mark.parametrize("input_timeout", [0, -1])
async def test_invalid_input_timeout_is_rejected(input_timeout: float, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="input_timeout"):
        async with serve(monkeypatch, make_agent(make_pay_tool()[0])[0], input_timeout=input_timeout):
            pass


@pytest.mark.parametrize("concurrent", [True, False])
async def test_waiting_runs_are_limited(concurrent: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    pay, paid = make_pay_tool()
    call: list[AnyMessage] = [tool_call_message("pay", {"amount": 500})]
    agent, _ = make_agent(pay, [call, call, call, [final_answer_message("Done")], call])
    async with serve(monkeypatch, agent, max_pending=2) as served:
        if concurrent:
            tasks = await asyncio.gather(*(served.send("Pay the invoice") for _ in range(3)))
        else:
            tasks = [await served.send("Pay the invoice") for _ in range(3)]
        waiting = [task for task in tasks if task.status.state == INPUT_REQUIRED]
        [failed] = [task for task in tasks if task.status.state == FAILED]
        assert len(waiting) == len(served.runs) == 2
        assert text_of(failed) == "The run was stopped, too many runs are waiting for an answer."
        assert paid == []

        # an answer makes room for another run
        assert (await served.send("yes", waiting[0])).status.state == COMPLETED
        assert (await served.send("Pay the invoice")).status.state == INPUT_REQUIRED
        assert paid == [500]


async def test_plain_runnable_fails_above_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    async with serve(monkeypatch, Survey(), max_pending=1) as served:
        assert (await served.send("Start")).status.state == INPUT_REQUIRED
        task = await served.send("Start")
        assert task.status.state == FAILED
        assert "too many runs are waiting" in text_of(task)
        assert len(served.runs) == 1


@pytest.mark.parametrize("max_pending", [0, -1])
async def test_invalid_max_pending_is_rejected(max_pending: int, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="max_pending"):
        async with serve(monkeypatch, make_agent(make_pay_tool()[0])[0], max_pending=max_pending):
            pass


@pytest.mark.parametrize("streaming", [True, False])
async def test_message_to_a_working_run_is_rejected(streaming: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    started, release = asyncio.Event(), asyncio.Event()
    paid: list[int] = []

    @tool
    async def pay(amount: int) -> str:
        """Pays an invoice."""
        started.set()
        await release.wait()
        paid.append(amount)
        return "paid"

    responses: list[list[AnyMessage]] = [
        [tool_call_message("pay", {"amount": 1})],
        [tool_call_message("pay", {"amount": 2})],
        [final_answer_message("Done")],
    ]
    async with serve(monkeypatch, make_agent(pay, responses)[0]) as served:
        task = await served.send("Pay the invoices")
        answer = asyncio.create_task(served.send("yes", task))
        await started.wait()
        with pytest.raises(UnsupportedOperationError, match="still running"):
            await asyncio.wait_for(served.send("yes", task, streaming=streaming), timeout=2)
        release.set()

        # the rejected message neither disturbs the run nor approves the tool that is asked next
        task = await answer
        await asyncio.sleep(0.05)
        assert (await served.get(task)).status.state == INPUT_REQUIRED
        assert '"amount": 2' in text_of(task)
        assert paid == [1]
        assert (await served.send("yes", task, streaming=streaming)).status.state == COMPLETED
        assert paid == [1, 2]


async def test_only_one_of_two_simultaneous_answers_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    pay, paid = make_pay_tool()
    responses: list[list[AnyMessage]] = [
        [tool_call_message("pay", {"amount": 1})],
        [tool_call_message("pay", {"amount": 2})],
        [final_answer_message("Done")],
    ]
    async with serve(monkeypatch, make_agent(pay, responses)[0]) as served:
        task = await served.send("Pay the invoices")
        results = await asyncio.gather(*(served.send("yes", task) for _ in range(2)), return_exceptions=True)
        await asyncio.sleep(0.05)
        assert [type(result) for result in results] == [a2a_types.Task, UnsupportedOperationError]
        assert (await served.get(task)).status.state == INPUT_REQUIRED
        assert paid == [1]


async def test_question_stays_open_after_an_invalid_request(monkeypatch: pytest.MonkeyPatch) -> None:
    pay, paid = make_pay_tool()
    async with serve(monkeypatch, make_agent(pay)[0]) as served:
        task = await served.send("Pay the invoice")
        with pytest.raises(A2AError, match="does not match"):
            await served.send("yes", a2a_types.Task(id=task.id, context_id="other"))
        assert (await served.send("yes", task)).status.state == COMPLETED
        assert paid == [500]


async def test_working_run_is_not_revealed_to_another_user(monkeypatch: pytest.MonkeyPatch) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    @tool
    async def pay(amount: int) -> str:
        """Pays an invoice."""
        started.set()
        await release.wait()
        return "paid"

    task_store = InMemoryTaskStore(owner_resolver=lambda context: context.state.get("user", "owner"))
    async with serve(monkeypatch, make_agent(pay)[0], task_store=task_store) as served:
        task = await served.send("Pay the invoice")
        answer = asyncio.create_task(served.send("yes", task))
        await started.wait()
        with pytest.raises(TaskNotFoundError):
            await asyncio.wait_for(served.send("yes", task, user="somebody else"), timeout=2)
        release.set()
        assert (await answer).status.state == COMPLETED


async def test_shutdown_stops_the_waiting_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    pay, paid = make_pay_tool()
    async with serve(monkeypatch, make_agent(pay)[0]) as served:
        await served.send("Pay the invoice")
        assert len(served.runs) == 1

    assert served.runs == []
    assert paid == []


async def test_answer_after_a_restart_does_not_approve_the_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    pay, paid = make_pay_tool()
    task_store = InMemoryTaskStore()
    async with serve(monkeypatch, make_agent(pay)[0], task_store=task_store) as served:
        task = await served.send("Pay the invoice")

    # the run is gone, so the agent starts over and the tool needs a new approval
    async with serve(monkeypatch, make_agent(pay)[0], task_store=task_store) as served:
        task = await served.send("yes", task)
        assert task.status.state == INPUT_REQUIRED
        assert paid == []
        assert (await served.send("yes", task)).status.state == COMPLETED
    assert paid == [500]


async def test_tasks_do_not_share_their_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    pay, paid = make_pay_tool()
    responses: list[list[AnyMessage]] = [
        [tool_call_message("pay", {"amount": 1})],
        [tool_call_message("pay", {"amount": 2})],
        [final_answer_message("Done")],
        [final_answer_message("Done")],
    ]
    async with serve(monkeypatch, make_agent(pay, responses)[0]) as served:
        first = await served.send("Pay the first invoice")
        second = await served.send("Pay the second invoice")
        assert (await served.send("yes", second)).status.state == COMPLETED
        assert (await served.get(first)).status.state == INPUT_REQUIRED
        assert paid == [2]
        assert (await served.send("no", first)).status.state == COMPLETED
        assert paid == [2]


async def test_explicit_handler_takes_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    pay, paid = make_pay_tool()
    agent = RequirementAgent(
        llm=SharedChatModel([[tool_call_message("pay", {"amount": 500})], [final_answer_message("Done")]]),
        tools=[pay],
        requirements=[AskPermissionRequirement([pay], handler=lambda tool, input: True)],
        memory=UnconstrainedMemory(),
    )
    async with serve(monkeypatch, agent) as served:
        assert (await served.send("Pay the invoice")).status.state == COMPLETED
    assert paid == [500]


class Survey(Runnable[RunnableOutput]):
    """Asks the client for a name and for an approval."""

    @property
    def emitter(self) -> Emitter:
        return Emitter.root().child(namespace=["survey"], creator=self)

    @runnable_entry
    async def run(self, input: list[AnyMessage], /, **kwargs: Any) -> RunnableOutput:
        name = await io_read("What is your name?")
        if name == "error":
            raise FrameworkError("Wrong name")
        accepted = await io_confirm(f"Register {name}?")
        return RunnableOutput(output=[AssistantMessage(f"{name}: {accepted}")])


async def test_plain_runnable_asks_the_client(monkeypatch: pytest.MonkeyPatch) -> None:
    async with serve(monkeypatch, Survey()) as served:
        client = served.agent()
        replies = [
            (await client.run(text, httpx_client=served.client)).last_message.text for text in ("Start", "Ada", "yes")
        ]
        assert replies == ["What is your name?", 'Register Ada?\n\nAnswer "yes" or "no".', "Ada: True"]
        assert served.runs == []


async def test_plain_runnable_reports_a_failure_on_the_task(monkeypatch: pytest.MonkeyPatch) -> None:
    async with serve(monkeypatch, Survey()) as served:
        task = await served.send("Start")
        task = await served.send("error", task)
    assert task.status.state == FAILED
    assert "Wrong name" in text_of(task)


async def test_no_pending_asyncio_task_is_left(monkeypatch: pytest.MonkeyPatch) -> None:
    pay, _ = make_pay_tool()
    async with serve(monkeypatch, make_agent(pay)[0]) as served:
        task = await served.send("Pay the invoice")
        await served.send("yes", task)
        await served.send("Pay the invoice")

    del served
    gc.collect()
    leaked = [task for task in asyncio.all_tasks() if "A2ARun" in repr(task.get_coro())]
    assert leaked == []
