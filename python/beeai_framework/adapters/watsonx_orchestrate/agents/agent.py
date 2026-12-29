# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import json
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Literal, NamedTuple, Unpack

import httpx

import beeai_framework.adapters.watsonx_orchestrate._api as watsonx_orchestrate_api
from beeai_framework.adapters.watsonx_orchestrate._api import ChatCompletionRequestBody, ChatCompletionResponse
from beeai_framework.adapters.watsonx_orchestrate._utils import (
    beeai_message_to_watsonx_orchestrate_message,
    map_watsonx_orchestrate_agent_input_to_bee_messages,
    watsonx_orchestrate_message_to_beeai_message,
)
from beeai_framework.adapters.watsonx_orchestrate.agents.events import (
    WatsonxOrchestrateAgentUpdateEvent,
    watsonx_orchestrate_agent_event_types,
)
from beeai_framework.adapters.watsonx_orchestrate.agents.types import WatsonxOrchestrateAgentOutput
from beeai_framework.agents import AgentOptions, BaseAgent
from beeai_framework.agents.errors import AgentError
from beeai_framework.backend import AnyMessage, AssistantMessage
from beeai_framework.context import RunContext
from beeai_framework.emitter import Emitter
from beeai_framework.memory import BaseMemory, UnconstrainedMemory
from beeai_framework.runnable import runnable_entry
from beeai_framework.utils.dicts import exclude_none
from beeai_framework.utils.lists import flatten
from beeai_framework.utils.strings import to_safe_word


class _SSEDelta(NamedTuple):
    content: str
    finish_reason: str | None
    response_id: str | None
    model: str | None


def _parse_chunk(raw: str) -> _SSEDelta | None:
    """Parse a single OpenAI-compatible SSE chat-completion payload into its content delta.

    Returns ``None`` when the payload is not a JSON object, and defensively skips any
    choices/deltas that are not the expected dict/list shapes, so a malformed or unexpected
    chunk is ignored rather than raising.
    """
    try:
        chunk = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(chunk, dict):
        return None
    content_parts: list[str] = []
    finish_reason: str | None = None
    choices = chunk.get("choices")
    for choice in choices if isinstance(choices, list) else []:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        content_parts.append((delta.get("content") if isinstance(delta, dict) else None) or "")
        finish_reason = choice.get("finish_reason") or finish_reason
    return _SSEDelta("".join(content_parts), finish_reason, chunk.get("id"), chunk.get("model"))


class WatsonxOrchestrateAgent(BaseAgent[WatsonxOrchestrateAgentOutput]):
    def __init__(
        self,
        *,
        agent_id: str,
        instance_url: str,
        memory: BaseMemory | None = None,
        name: str | None = None,
        thread_id: str | None = None,
        api_key: str | None = None,
        auth_type: Literal["iam", "jwt"] = "iam",
    ) -> None:
        super().__init__()
        self._memory = memory or UnconstrainedMemory()
        self._instance_url = instance_url.rstrip("/")
        self._name = name or f"watsonx_orchestrate_agent_{agent_id}"
        self._thread_id: str = thread_id or str(uuid.uuid4().hex)
        self._auth_type = auth_type
        self._api_key = api_key
        self._agent_id = agent_id

    @property
    def name(self) -> str:
        return self._name

    @runnable_entry
    async def run(
        self, input: str | list[str] | AnyMessage | list[AnyMessage] | None, /, **kwargs: Unpack[AgentOptions]
    ) -> WatsonxOrchestrateAgentOutput:
        async def handler(context: RunContext) -> WatsonxOrchestrateAgentOutput:
            async with self._create_client() as client:
                input_messages = map_watsonx_orchestrate_agent_input_to_bee_messages(input)
                await self.memory.add_many(input_messages)

                content = ""
                finish_reason = "stop"
                response_id = str(uuid.uuid4())
                model_name = self._agent_id

                async with client.stream(
                    "POST",
                    f"{self._agent_id}/chat/completions",
                    json=ChatCompletionRequestBody(
                        messages=flatten(
                            [beeai_message_to_watsonx_orchestrate_message(msg) for msg in self.memory.messages]
                        ),
                        stream=True,
                    ).model_dump(),
                ) as streaming_response:
                    if streaming_response.is_error:
                        # Read the body so the server's error detail isn't lost when raising.
                        await streaming_response.aread()
                    streaming_response.raise_for_status()

                    async for line in streaming_response.aiter_lines():
                        line = line.strip()
                        if not line or not line.startswith("data:"):
                            continue
                        # SSE allows an optional single space after "data:".
                        raw = line[5:].lstrip(" ").strip()
                        if raw == "[DONE]":
                            break
                        delta = _parse_chunk(raw)
                        if delta is None:
                            continue
                        response_id = delta.response_id or response_id
                        model_name = delta.model or model_name
                        if delta.finish_reason:
                            finish_reason = delta.finish_reason
                        if delta.content:
                            content += delta.content
                            await context.emitter.emit(
                                "update",
                                WatsonxOrchestrateAgentUpdateEvent(delta=delta.content, content=content),
                            )

                response_data = ChatCompletionResponse(
                    id=response_id,
                    object="thread.message.delta",
                    created=int(time.time()),
                    model=model_name,
                    choices=[
                        watsonx_orchestrate_api.ChatCompletionChoice(
                            index=0,
                            message=watsonx_orchestrate_api.ChatMessageResponse(
                                role="assistant",
                                content=content,
                            ),
                            finish_reason=finish_reason,
                        )
                    ],
                )
                result = watsonx_orchestrate_message_to_beeai_message(
                    watsonx_orchestrate_api.ChatMessage(
                        role=response_data.choices[-1].message.role,
                        content=response_data.choices[-1].message.content,
                        tool_calls=None,
                        tool_call_id=None,
                    )
                )
                assert isinstance(result, AssistantMessage), "Result must be instanceof AssistantMessage"
                await self.memory.add(result)
                return WatsonxOrchestrateAgentOutput(
                    output=[result],
                    raw=response_data.model_dump(),
                )

        return await handler(RunContext.get())

    async def check_agent_exists(
        self,
    ) -> None:
        async with self._create_client() as client:
            response = await client.get("agents")
            response.raise_for_status()
            agents = response.json()
            agent = any(agent["name"] == self._name for agent in agents)
            if not agent:
                raise AgentError(f"Agent with ID {self._agent_id} does not exist.")

    @property
    def memory(self) -> BaseMemory:
        return self._memory

    @memory.setter
    def memory(self, memory: BaseMemory) -> None:
        self._memory = memory

    async def clone(self) -> "WatsonxOrchestrateAgent":
        cloned = WatsonxOrchestrateAgent(
            agent_id=self._agent_id,
            instance_url=self._instance_url,
            memory=await self.memory.clone(),
            name=self._name,
            thread_id=self._thread_id,
            api_key=self._api_key,
            auth_type=self._auth_type,
        )
        cloned.middlewares.extend(self.middlewares)
        cloned.emitter = await self.emitter.clone()
        return cloned

    def _create_emitter(self) -> Emitter:
        return Emitter.root().child(
            namespace=["watsonx_orchestrate", "agent", to_safe_word(self._name)],
            creator=self,
            events=watsonx_orchestrate_agent_event_types,
        )

    @asynccontextmanager
    async def _create_client(self) -> AsyncGenerator[httpx.AsyncClient, None]:
        async with httpx.AsyncClient(
            base_url=f"{self._instance_url}/v1/orchestrate",
            headers=exclude_none(
                {
                    "IAM-API-KEY": self._api_key if self._auth_type == "iam" else None,
                    "Authorization": f"Bearer {self._api_key}" if self._auth_type == "jwt" else None,
                }
            ),
        ) as client:
            yield client
