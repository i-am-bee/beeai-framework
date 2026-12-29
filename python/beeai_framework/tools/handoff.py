# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import contextlib
from functools import cached_property
from typing import Any, Self

from pydantic import BaseModel, Field

from beeai_framework.agents import BaseAgent
from beeai_framework.backend import AnyMessage, AssistantMessage, SystemMessage, UserMessage
from beeai_framework.context import RunContext
from beeai_framework.emitter import Emitter
from beeai_framework.emitter.errors import EmitterError
from beeai_framework.errors import AbortError, FrameworkError
from beeai_framework.memory import BaseMemory
from beeai_framework.runnable import Runnable
from beeai_framework.tools import StringToolOutput, Tool, ToolError, ToolRunOptions
from beeai_framework.utils.cloneable import Cloneable
from beeai_framework.utils.lists import find_index
from beeai_framework.utils.strings import to_safe_word


class HandoffSchema(BaseModel):
    task: str = Field(description="Clearly defined task for the agent to work on based on his abilities.")


class HandoffTool(Tool[HandoffSchema, ToolRunOptions, StringToolOutput]):
    """Delegates a task to an expert agent"""

    def __init__(
        self,
        target: Runnable[Any],
        *,
        name: str | None = None,
        description: str | None = None,
        propagate_inputs: bool = True,
    ) -> None:
        """Delegates a task to a specified expert agent.

        Args:
            target: The agent that will handle the delegated task.
            name: Custom tool name. Defaults to the target's metadata name.
            description: Custom tool description. Defaults to the target's metadata description.
            propagate_inputs: Passes the tool's input to the target agent as the user input.
        """
        super().__init__()
        self._target = target
        if isinstance(target, BaseAgent):
            self._name = name or target.meta.name
            self._description = description or target.meta.description
        else:
            self._name = name or target.__class__.__name__
            self._description = description or (target.__class__.__doc__ or "")

        self._name = to_safe_word(self._name)
        self._propagate_inputs = propagate_inputs

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    @cached_property
    def input_schema(self) -> type[HandoffSchema]:
        return HandoffSchema

    async def _run(self, input: HandoffSchema, options: ToolRunOptions | None, context: RunContext) -> StringToolOutput:
        memory: BaseMemory | None = None
        with contextlib.suppress(AttributeError):
            memory = context.context["state"]["memory"]

        if not memory or not isinstance(memory, BaseMemory):
            raise ToolError("No memory found in the context.")

        # pyrefly: ignore [bad-assignment]
        target: Runnable[Any] = await self._target.clone() if isinstance(self._target, Cloneable) else self._target

        non_system_messages = [msg for msg in memory.messages if not isinstance(msg, SystemMessage)]
        last_valid_msg_index = find_index(
            non_system_messages,
            lambda msg: not isinstance(msg, AssistantMessage) or not msg.get_tool_calls(),
            reverse_traversal=True,
            fallback=-1,
        )
        messages: list[AnyMessage] = []
        if isinstance(target, BaseAgent):
            target.memory.reset()
            await target.memory.add_many(non_system_messages[: last_valid_msg_index + 1])
        else:
            messages = non_system_messages[: last_valid_msg_index + 1]

        if self._propagate_inputs:
            messages.append(UserMessage(content=input.task))

        try:
            response = await target.run(messages)
        except (AbortError, EmitterError):
            # the caller was aborted or one of its event handlers (e.g. a middleware) refused to go on
            raise
        except FrameworkError as e:
            # agents only handle a ToolError, anything else would end the run of the calling agent
            error = ToolError(f"The '{self._name}' agent failed.", cause=e)
            error.retryable = e.retryable
            raise error from e
        return StringToolOutput(response.last_message.text)

    def _create_emitter(self) -> Emitter:
        return Emitter.root().child(
            namespace=["tool", "handoff"],
            creator=self,
        )

    async def clone(self) -> Self:
        tool = self.__class__(
            target=self._target,
            name=self._name,
            description=self._description,
            propagate_inputs=self._propagate_inputs,
        )
        tool._cache = await self._cache.clone()
        tool.middlewares.extend(self.middlewares)
        return tool
