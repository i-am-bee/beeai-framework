# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import asyncio
from contextlib import AbstractContextManager, nullcontext
from typing import Generic

from typing_extensions import TypeVar, override

from beeai_framework.adapters.a2a.agents._utils import convert_a2a_to_framework_message
from beeai_framework.adapters.a2a.serve._run import A2ARun
from beeai_framework.adapters.a2a.serve.context import A2AContext
from beeai_framework.emitter import Emitter
from beeai_framework.memory import UnconstrainedMemory
from beeai_framework.runnable import AnyRunnableTypeVar
from beeai_framework.serve import MemoryManager
from beeai_framework.utils.cloneable import Cloneable

try:
    import a2a.server.agent_execution as a2a_agent_execution
    import a2a.server.events as a2a_events
    import a2a.server.tasks as a2a_server_tasks
    import a2a.types as a2a_types
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "Optional module [a2a] not found.\nRun 'pip install \"beeai-framework[a2a]\"' to install."
    ) from e

from beeai_framework.agents import AnyAgent
from beeai_framework.logger import Logger

AnyAgentLike = TypeVar("AnyAgentLike", bound=AnyAgent, default=AnyAgent)

logger = Logger(__name__)

DEFAULT_INPUT_TIMEOUT = 300.0
"""Seconds a run waits for the client to answer a question (e.g. a tool approval)."""

DEFAULT_MAX_PENDING = 128
"""Number of runs that can wait for an answer at the same time."""


class BaseA2AExecutor(a2a_agent_execution.AgentExecutor, Generic[AnyRunnableTypeVar]):
    def __init__(
        self,
        runnable: AnyRunnableTypeVar,
        agent_card: a2a_types.AgentCard,
        *,
        memory_manager: MemoryManager,
        input_timeout: float | None = None,
        max_pending: int | None = None,
    ) -> None:
        super().__init__()
        if input_timeout is not None and input_timeout <= 0:
            raise ValueError("The input_timeout must be greater than 0.")
        if max_pending is not None and max_pending <= 0:
            raise ValueError("The max_pending must be greater than 0.")
        self._runnable = runnable
        self.agent_card = agent_card
        self._input_timeout = input_timeout or DEFAULT_INPUT_TIMEOUT
        self._max_pending = max_pending or DEFAULT_MAX_PENDING
        self._runs: list[A2ARun] = []
        self._memory_manager = memory_manager

    @override
    async def execute(
        self,
        context: a2a_agent_execution.RequestContext,
        event_queue: a2a_events.EventQueue,
    ) -> None:
        run = self._find_run(context.task_id)
        if run and run.suspended:
            await run.resume(context, event_queue)
        elif not run or not run.asked:
            run = self._start_run(context, event_queue)
        await run.wait()

    async def _process_run(self, run: A2ARun) -> None:
        """Runs the served runnable and reports the outcome."""
        context, signal = run.context, run.signal
        if not context.message:
            raise ValueError("No message found in the request context.")

        cloned_runnable = await self._runnable.clone() if isinstance(self._runnable, Cloneable) else self._runnable
        memory = None
        if context.context_id:
            try:
                memory = await self._memory_manager.get(context.context_id)
            except KeyError:
                memory = UnconstrainedMemory()
                await self._memory_manager.set(context.context_id, memory)

            await memory.add(convert_a2a_to_framework_message(context.message))

        messages = memory.messages if memory else [convert_a2a_to_framework_message(context.message)]

        # cancel() has already reported the canceled status for this task
        if signal.aborted:
            return

        try:
            with A2AContext(context=context, event_queue=run.event_queue):
                # pyrefly: ignore [missing-attribute]
                data = await cloned_runnable.run(messages, signal=signal)
                # cancel() has already reported the canceled status for this task
                if signal.aborted:
                    return
                if memory is not None:
                    await memory.add(data.last_message)

                await run.reply(data.last_message.text)

        except Exception as e:
            # cancel() has already reported the canceled status; any abort it didn't cause
            # (e.g. a timeout) leaves the signal untouched and is still reported
            if signal.aborted:
                return
            logger.exception("Exception during execution")
            await run.reply(str(e), failed=True)

    @override
    async def cancel(
        self,
        context: a2a_agent_execution.RequestContext,
        event_queue: a2a_events.EventQueue,
    ) -> None:
        if run := self._find_run(context.task_id):
            run.abort()

        updater = a2a_server_tasks.TaskUpdater(event_queue, context.task_id, context.context_id)  # type: ignore[arg-type]
        await updater.cancel()

    async def aclose(self) -> None:
        """Stops the runs that wait for an answer of the client, no request is there to stop them."""
        await asyncio.gather(*(run.close() for run in list(self._runs)))

    def claim_run(self, task_id: str) -> AbstractContextManager[None]:
        """Rejects a message of a task whose run is working after an answer, see `A2ARun.claim`."""
        run = self._find_run(task_id)
        return run.claim() if run else nullcontext()

    def _can_wait(self) -> bool:
        return sum(run.waiting for run in self._runs) < self._max_pending

    def _find_run(self, task_id: str | None) -> A2ARun | None:
        # the latest one, a follow-up request for the same task may have started its own run meanwhile
        return next((run for run in reversed(self._runs) if task_id and run.context.task_id == task_id), None)

    def _start_run(self, context: a2a_agent_execution.RequestContext, event_queue: a2a_events.EventQueue) -> A2ARun:
        # registered before any await, so a cancel() that arrives during the setup still aborts this run
        run = A2ARun(context, event_queue, input_timeout=self._input_timeout, can_wait=self._can_wait)
        self._runs.append(run)
        run.start(self._process_run, on_done=lambda: self._runs.remove(run))
        return run

    async def _process_events(
        self, emitter: Emitter, context: a2a_agent_execution.RequestContext, updater: a2a_server_tasks.TaskUpdater
    ) -> None:
        pass
