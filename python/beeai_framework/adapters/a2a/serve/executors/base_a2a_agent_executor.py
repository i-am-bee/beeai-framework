# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from typing_extensions import TypeVar, override

from beeai_framework.adapters.a2a.agents._utils import convert_a2a_to_framework_message
from beeai_framework.adapters.a2a.serve.executors.base_a2a_executor import BaseA2AExecutor
from beeai_framework.backend.message import (
    AnyMessage,
)
from beeai_framework.serve import MemoryManager, init_agent_memory
from beeai_framework.serve.utils import agent_execution_options
from beeai_framework.utils.cloneable import Cloneable

try:
    import a2a.helpers as a2a_helpers
    import a2a.server.agent_execution as a2a_agent_execution
    import a2a.server.events as a2a_events
    import a2a.server.tasks as a2a_server_tasks
    import a2a.types as a2a_types
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "Optional module [a2a] not found.\nRun 'pip install \"beeai-framework[a2a]\"' to install."
    ) from e

from beeai_framework.agents import AgentExecutionConfig, AnyAgent
from beeai_framework.logger import Logger

AnyAgentLike = TypeVar("AnyAgentLike", bound=AnyAgent, default=AnyAgent)

logger = Logger(__name__)


class BaseA2AAgentExecutor(BaseA2AExecutor[AnyAgentLike]):
    def __init__(
        self,
        agent: AnyAgentLike,
        agent_card: a2a_types.AgentCard,
        *,
        memory_manager: MemoryManager,
        send_trajectory: bool | None = True,
        execution: AgentExecutionConfig | None = None,
    ) -> None:
        super().__init__(runnable=agent, agent_card=agent_card, memory_manager=memory_manager)
        self._send_trajectory = send_trajectory
        self._execution_options = agent_execution_options(execution)

    @override
    async def execute(
        self,
        context: a2a_agent_execution.RequestContext,
        event_queue: a2a_events.EventQueue,
    ) -> None:
        agent: AnyAgentLike = self._runnable
        updater = a2a_server_tasks.TaskUpdater(event_queue, context.task_id, context.context_id)  # type: ignore[arg-type]
        # registered before any await, so a cancel() that arrives during the setup still aborts this run
        with self._abort_signal(context.task_id) as signal:
            if not context.current_task:
                if not context.message:
                    raise ValueError("No message found in the request context.")
                # a2a-sdk 1.x rejects status updates of a new task until the task itself is enqueued
                task = a2a_helpers.new_task_from_user_message(context.message)
                context.current_task = task
                await event_queue.enqueue_event(task)

            cloned_agent = await agent.clone() if isinstance(agent, Cloneable) else agent
            # pyrefly: ignore [bad-argument-type]
            await init_agent_memory(cloned_agent, self._memory_manager, context.context_id)
            new_messages = _extract_request_messages(context)

            # cancel() has already reported the canceled status for this task
            if signal.aborted:
                return

            await updater.start_work()
            try:
                # pyrefly: ignore [missing-attribute]
                response = await cloned_agent.run(new_messages, signal=signal, **self._execution_options).observe(
                    lambda emitter: self._process_events(emitter, context, updater) if self._send_trajectory else ...
                )
                if signal.aborted:
                    return

                await updater.complete(
                    a2a_helpers.new_text_message(
                        response.last_message.text,
                        context_id=context.context_id,
                        task_id=context.task_id,
                    )
                )

            except Exception as e:
                # cancel() has already reported the canceled status; any abort it didn't cause
                # (e.g. a timeout) leaves the signal untouched and is still reported
                if signal.aborted:
                    return
                logger.exception("Exception during execution")
                await updater.failed(
                    message=a2a_helpers.new_text_message(
                        str(e), context_id=context.context_id, task_id=context.task_id
                    ),
                )


def _extract_request_messages(context: a2a_agent_execution.RequestContext) -> list[AnyMessage]:
    messages = list(context.current_task.history) if context.current_task else []
    # a2a-sdk 1.x stores the incoming message in the task history only after the first update of this request
    if context.message and all(message.message_id != context.message.message_id for message in messages):
        messages.append(context.message)
    return [convert_a2a_to_framework_message(message) for message in messages]
