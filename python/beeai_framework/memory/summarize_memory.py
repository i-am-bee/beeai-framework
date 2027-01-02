# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import asyncio
from collections.abc import Iterable

from beeai_framework.backend.chat import ChatModel
from beeai_framework.backend.message import AnyMessage, AssistantMessage, SystemMessage, ToolMessage, UserMessage
from beeai_framework.memory.base_memory import BaseMemory
from beeai_framework.utils.strings import to_json


def _format_message(message: AnyMessage) -> str:
    """Render a message for the summary prompt, including tool calls and tool results.

    ``Message.text`` only joins text parts, so a tool call or tool result (which is how agents
    such as RequirementAgent store tool use and their final answer) would otherwise be blank.
    """
    parts = [message.text] if message.text else []
    if isinstance(message, AssistantMessage):
        parts.extend(f"[called {call.tool_name}({call.args})]" for call in message.get_tool_calls())
    elif isinstance(message, ToolMessage):
        parts.extend(
            f"[{result.tool_name} returned: "
            f"{result.result if isinstance(result.result, str) else to_json(result.result, sort_keys=False)}]"
            for result in message.get_tool_results()
        )
    return f"{message.role}: {' '.join(parts)}"


class SummarizeMemory(BaseMemory):
    """Memory implementation that summarizes conversations."""

    def __init__(self, model: ChatModel) -> None:
        self._messages: list[AnyMessage] = []
        self._model = model
        self._generation = 0
        self._replacement_backup: list[AnyMessage] | None = None

    @property
    def messages(self) -> list[AnyMessage]:
        return self._messages

    async def add(self, message: AnyMessage, index: int | None = None) -> None:
        """Add a message and trigger summarization if needed."""
        await self.add_many([message])

    async def add_many(self, messages: Iterable[AnyMessage], start: int | None = None) -> None:
        """Add multiple messages and summarize."""
        new_messages = list(messages)
        if not new_messages:
            return

        generation = self._generation
        while True:
            previous = self._messages
            summary = await self._summarize_messages(previous + new_messages)
            # reset() drops pending writes, even if the memory was already empty.
            if generation != self._generation:
                return
            if previous is self._messages:
                self._messages = [SystemMessage(summary)]
                return
            # Another write or a deletion replaced the history. Retry with the current one.

    async def replace(self, messages: Iterable[AnyMessage]) -> None:
        """Replace the stored history. If summarizing the new messages fails, put the current ones back and re-raise."""
        new = list(messages)
        # Overlapping replacements inherit the history that still needs rollback.
        previous = (self._replacement_backup or []) + self._messages
        self.reset()
        self._replacement_backup = previous
        generation = self._generation
        try:
            await self.add_many(new)
        except (Exception, asyncio.CancelledError):
            # Adding the messages back would call the model that just failed.
            if generation == self._generation:
                self._messages = previous + self._messages
                self._replacement_backup = None
            raise
        if generation == self._generation:
            self._replacement_backup = None

    async def _summarize_messages(self, messages: list[AnyMessage]) -> str:
        """Summarize a list of messages using the LLM."""
        if not messages:
            return ""

        prompt = UserMessage(
            """Summarize the following conversation. Be concise but include all key information.

Previous messages:
{}

Summary:""".format("\n".join([_format_message(msg) for msg in messages]))
        )

        response = await self._model.run([prompt])

        # A streamed response merges its chunks into one message with a text part per
        # chunk, so read all of them rather than the first.
        return response.get_text_content()

    async def delete(self, message: AnyMessage) -> bool:
        """Delete a message from memory."""
        remaining = self._messages.copy()
        try:
            remaining.remove(message)
        except ValueError:
            return False
        # Replace the list so that pending writes notice and summarize without the deleted message.
        self._messages = remaining
        return True

    def reset(self) -> None:
        """Clear all messages from memory."""
        self._messages.clear()
        self._replacement_backup = None
        self._generation += 1

    async def clone(self) -> "SummarizeMemory":
        cloned = SummarizeMemory(await self._model.clone())
        cloned._messages = self._messages.copy()
        return cloned
