# Copyright 2026 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import contextvars
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from typing import Any, cast

from beeai_framework.context import storage as run_context_storage
from beeai_framework.logger import Logger
from beeai_framework.utils.cancellation import AbortController, AbortSignal
from beeai_framework.utils.io import IOConfirmHandler, format_confirm_prompt, setup_io_context

try:
    import a2a.helpers as a2a_helpers
    import a2a.server.agent_execution as a2a_agent_execution
    import a2a.server.events as a2a_events
    import a2a.server.tasks as a2a_server_tasks
    import a2a.types as a2a_types
    import a2a.utils.errors as a2a_errors
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "Optional module [a2a] not found.\nRun 'pip install \"beeai-framework[a2a]\"' to install."
    ) from e

logger = Logger(__name__)

_CONFIRM_ANSWERS = {"yes": True, "y": True, "true": True, "no": False, "n": False, "false": False}


class A2ARun:
    """One run of the served runnable, which can span several requests of the same task.

    a2a-sdk hands over the next message of a task only once the current request has returned. The run therefore has
    its own asyncio task: when it asks the client something, the task becomes `input-required`, the request returns,
    and the run stays suspended until the next message of the task brings the answer.
    """

    def __init__(
        self,
        context: a2a_agent_execution.RequestContext,
        event_queue: a2a_events.EventQueue,
        *,
        input_timeout: float,
        can_wait: Callable[[], bool],
    ) -> None:
        self.context = context
        self.event_queue = event_queue
        self.updater = a2a_server_tasks.TaskUpdater(event_queue, context.task_id, context.context_id)  # type: ignore[arg-type]
        self.asked = False
        """Whether the client was asked something, the rest of the run is then reported on the task."""
        self._input_timeout = input_timeout
        self._can_wait = can_wait
        self._controller = AbortController()
        self._task: asyncio.Task[None] | None = None
        self._answer: asyncio.Future[a2a_types.Message] | None = None
        self._claimed: asyncio.Future[a2a_types.Message] | None = None
        self._question = ""
        self._suspended = asyncio.Event()
        self._stop_reason: str | None = None
        # tools can run concurrently, but a task can only ask one question at a time
        self._ask_lock = asyncio.Lock()

    @property
    def signal(self) -> AbortSignal:
        return self._controller.signal

    @property
    def suspended(self) -> bool:
        return self._suspended.is_set()

    @property
    def waiting(self) -> bool:
        """Whether a question is open, which is the case slightly before the run is suspended."""
        return self._answer is not None

    @contextmanager
    def claim(self) -> Iterator[None]:
        """Reserves the open question for one request, and rejects the request if there is none to answer.

        a2a-sdk queues a message that arrives while the run is working. It is then either dropped, or taken as the
        answer to a later question that the client has not seen yet.
        """
        # a run that is about to fail accepts the message, the client then gets the failed task
        if not self.asked or self._stop_reason:
            yield
            return
        question = self._answer
        if question is None or question is self._claimed:
            raise a2a_errors.UnsupportedOperationError(
                message=f"Task {self.context.task_id} is still running, it accepts a message only when it asks for one."
            )
        self._claimed = question
        try:
            yield
        finally:
            # the request can fail before it reaches the run, the question then stays open for another one
            if self._claimed is question:
                self._claimed = None

    def start(self, body: Callable[[A2ARun], Awaitable[None]], on_done: Callable[[], None]) -> None:
        def done(task: asyncio.Task[None]) -> None:
            on_done()
            # nobody else sees the error of a run that ends while no request waits for it
            if not task.cancelled() and (error := task.exception()):
                logger.debug(f"The run of the task {self.context.task_id} has failed: {error!r}")

        # the request can come from a run in the same process, which ends before this one if a question is asked
        detached = contextvars.copy_context()
        detached.run(run_context_storage.set, None)  # type: ignore[arg-type]
        self._task = asyncio.create_task(self._drive(body), context=detached)
        self._task.add_done_callback(done)

    async def _drive(self, body: Callable[[A2ARun], Awaitable[None]]) -> None:
        reset = setup_io_context(read=self._read, confirm=cast(IOConfirmHandler, self._confirm))
        try:
            await body(self)
        except asyncio.CancelledError:
            if not self._stop_reason:
                raise
            await self.updater.failed(self._message(self._stop_reason))
        finally:
            reset()

    async def wait(self) -> None:
        """Waits until the run ends or asks the client something."""
        assert self._task is not None
        suspended = asyncio.create_task(self._suspended.wait())
        try:
            await asyncio.wait((self._task, suspended), return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            await self.close()
            raise
        finally:
            suspended.cancel()
        if self._task.done() and not self._task.cancelled():
            self._task.result()

    async def resume(self, context: a2a_agent_execution.RequestContext, event_queue: a2a_events.EventQueue) -> None:
        """Hands the message of a new request to the suspended run."""
        self.event_queue = self.updater.event_queue = event_queue
        history = context.current_task.history if context.current_task else []
        if not context.message or any(message.message_id == context.message.message_id for message in history):
            # a repeated message has answered an earlier question, it says nothing about the current one
            logger.warning(f"Ignoring a repeated message of the task {context.task_id}.")
            self._claimed = None
            await self.updater.requires_input(self._message(self._question))
            return
        # consumed before any await, so it can't be answered twice nor expire meanwhile
        answer, self._answer = self._answer, None
        self._suspended.clear()
        assert answer is not None
        try:
            # also adds the answer to the history of the task
            await self.updater.start_work()
        except BaseException:
            await self.close()
            raise
        if not answer.done():
            answer.set_result(context.message)

    async def reply(self, text: str, *, failed: bool = False) -> None:
        """Reports the outcome of a plain runnable."""
        if not self.asked:
            # no task is stored for a plain reply, so it must not reference one
            await self.event_queue.enqueue_event(a2a_helpers.new_text_message(text, context_id=self.context.context_id))
        elif failed:
            await self.updater.failed(self._message(text))
        else:
            await self.updater.complete(self._message(text))

    def abort(self) -> None:
        self._controller.abort()
        # nothing runs that could notice the signal
        if self.suspended and self._task:
            self._task.cancel()

    async def close(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def _ask(self, prompt: str) -> a2a_types.Message:
        async with self._ask_lock:
            if not self.context.current_task:
                # a plain runnable replies with a message, but only a task can wait for an input
                task = a2a_helpers.new_task_from_user_message(self.context.message)  # type: ignore[arg-type]
                self.context.current_task = task
                await self.event_queue.enqueue_event(task)
            self.asked = True

            loop = asyncio.get_running_loop()
            answer = loop.create_future()
            if not self._can_wait():
                self._stop("The run was stopped, too many runs are waiting for an answer.")
                return await answer  # never answered, the cancellation arrives here
            # counts as waiting before any await, so concurrent runs can't exceed the limit
            self._answer = answer
            self._question = prompt
            await self.updater.requires_input(self._message(prompt))
            timer = loop.call_later(self._input_timeout, self._expire, answer)
            self._suspended.set()
            try:
                return await answer
            finally:
                timer.cancel()
                self._suspended.clear()

    async def _read(self, prompt: str) -> str:
        return a2a_helpers.get_message_text(await self._ask(prompt))

    async def _confirm(self, prompt: str, **kwargs: Any) -> bool:
        question = f'{format_confirm_prompt(prompt, kwargs.get("data"))}\n\nAnswer "yes" or "no".'
        while True:
            answer = await self._read(question)
            decision = _CONFIRM_ANSWERS.get(answer.strip().rstrip(".!").lower())
            if decision is not None:
                return decision
            # neither an approval nor a refusal, so ask again instead of guessing

    def _expire(self, answer: asyncio.Future[a2a_types.Message]) -> None:
        # already answered
        if self._answer is not answer:
            return
        self._stop(f"The run was stopped, no answer was received within {self._input_timeout:g} seconds.")

    def _stop(self, reason: str) -> None:
        """Ends the run and fails the task, the tool that asked is not executed."""
        assert self._task is not None
        self._answer = None
        self._stop_reason = reason
        self._suspended.clear()
        self._task.cancel()

    def _message(self, text: str) -> a2a_types.Message:
        return a2a_helpers.new_text_message(text, context_id=self.context.context_id, task_id=self.context.task_id)
