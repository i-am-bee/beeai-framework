# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import inspect
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any, NotRequired

from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.messages.ai import UsageMetadata, add_usage
from langchain_core.runnables import Runnable as LCRunnable
from langchain_core.runnables import RunnableGenerator, RunnableLambda
from typing_extensions import TypedDict, Unpack

from beeai_framework.adapters.langchain.backend._utils import beeai_tool_to_lc_tool, to_beeai_messages, to_lc_messages
from beeai_framework.backend import ChatModel, ChatModelError, ChatModelOutput
from beeai_framework.backend.chat import ChatModelKwargs
from beeai_framework.backend.constants import ProviderName
from beeai_framework.backend.types import ChatModelInput, ChatModelParameters, ChatModelUsage
from beeai_framework.context import RunContext

__all__ = ["LangChainChatModel"]

_NOT_FORWARDED = {"stop_sequences", "stream"}


class LCModelResponse(TypedDict):
    output: BaseMessage
    output_structured: Any | None
    provider_message_id: NotRequired[str]


async def _to_stream_responses(chunks: AsyncIterator[BaseMessage]) -> AsyncIterator[LCModelResponse]:
    # LangChain reports usage as per-chunk deltas, so pass on the running total.
    usage: UsageMetadata | None = None
    stream_id: str | None = None
    found_provider_id = False
    async for chunk in chunks:
        # Keep the event ID stable even when the provider ID arrives later.
        if stream_id is None:
            stream_id = chunk.id

        updates: dict[str, Any] = {"id": stream_id}
        if isinstance(chunk, AIMessage) and chunk.usage_metadata:
            usage = add_usage(usage, chunk.usage_metadata)
            updates["usage_metadata"] = usage
        response = LCModelResponse(output=chunk.model_copy(update=updates), output_structured=None)
        if not found_provider_id and chunk.id and not chunk.id.startswith("lc_run"):
            found_provider_id = True
            if chunk.id != stream_id:
                response["provider_message_id"] = chunk.id
        yield response


class LangChainChatModel(ChatModel):
    def __init__(self, model: BaseChatModel, **kwargs: Unpack[ChatModelKwargs]) -> None:
        super().__init__(**kwargs)
        self._model = model

    @property
    def model_id(self) -> str:
        # copied from the LC Base Class
        if hasattr(self._model, "model") and isinstance(self._model.model, str):
            return self._model.model
        elif hasattr(self._model, "model_name") and isinstance(self._model.model_name, str):
            return self._model.model_name
        else:
            return "unknown"

    @property
    def provider_id(self) -> ProviderName:
        return "langchain"

    def _stop_sequences(self, input: ChatModelInput) -> list[str] | None:
        # Per-call stop sequences take precedence over the model-level ones.
        return input.stop_sequences if input.stop_sequences is not None else self.parameters.stop_sequences

    def _prepare_model(
        self, input: ChatModelInput, *, stream: bool = False
    ) -> LCRunnable[LanguageModelInput, LCModelResponse]:
        parameters = self.parameters.model_dump(exclude_none=True, exclude={"stop_sequences", "stream", "tool_choice"})

        # Note: setting via bind might not work for certain providers
        for key, value in parameters.items():
            if hasattr(self._model, key):
                setattr(self._model, key, value)

        # Stop sequences may differ per call, so set them on a copy to keep the user's own "stop".
        # They cannot be passed only at invoke time: "with_structured_output" does not forward them.
        llm = self._model
        overrides: dict[str, Any] = {}
        stop = self._stop_sequences(input)
        if stop is not None and hasattr(llm, "stop"):
            overrides["stop"] = stop
        # Parameters passed on this call (temperature, max_tokens, ...) win over the model-level ones.
        for key in input.model_fields_set & set(ChatModelParameters.model_fields) - _NOT_FORWARDED:
            value = getattr(input, key)
            if value is not None and hasattr(llm, key):
                overrides[key] = value
        if overrides:
            llm = llm.model_copy(update=overrides)

        if input.tools:
            tools = [beeai_tool_to_lc_tool(tool) for tool in (input.tools or [])]
            tool_choice = str(input.tool_choice) if input.tool_choice else None
            bind_kwargs: dict[str, Any] = {}
            # Only some models (e.g. ChatOpenAI) take this; others would pass it on to the provider as is.
            if "parallel_tool_calls" in inspect.signature(llm.bind_tools).parameters:
                bind_kwargs["parallel_tool_calls"] = (
                    input.parallel_tool_calls
                    if input.parallel_tool_calls is not None
                    else self.allow_parallel_tool_calls
                )
            llm_with_tools = llm.bind_tools(
                tools, tool_choice=tool_choice, strict=self.use_strict_tool_schema, **bind_kwargs
            )
            if stream:
                return llm_with_tools | RunnableGenerator(_to_stream_responses)
            return llm_with_tools | RunnableLambda(lambda data: LCModelResponse(output=data, output_structured=None))
        elif input.response_format:
            return llm.with_structured_output(schema=input.response_format, include_raw=True) | RunnableLambda(
                lambda data: LCModelResponse(output=data["raw"], output_structured=data["parsed"])
            )
        elif stream:
            # A RunnableLambda would collect the whole response before emitting it.
            return llm | RunnableGenerator(_to_stream_responses)
        else:
            return llm | RunnableLambda(lambda data: LCModelResponse(output=data, output_structured=None))

    async def _create(self, input: ChatModelInput, run: RunContext) -> ChatModelOutput:
        input_messages = to_lc_messages(input.messages)
        model = self._prepare_model(input)
        lc_response = await model.ainvoke(input=input_messages, stop=self._stop_sequences(input))
        return self._transform_output(lc_response)

    async def _create_stream(self, input: ChatModelInput, run: RunContext) -> AsyncGenerator[ChatModelOutput]:
        input_messages = to_lc_messages(input.messages)
        model = self._prepare_model(input, stream=True)

        tmp_chunk: ChatModelOutput | None = None
        async for _chunk in model.astream(input=input_messages, stop=self._stop_sequences(input)):
            if _chunk is None:
                continue

            chunk = self._transform_output(_chunk)

            if tmp_chunk is None:
                tmp_chunk = chunk
            else:
                tmp_chunk.merge(chunk)

            if tmp_chunk.is_valid():
                yield tmp_chunk
                tmp_chunk = None

        if tmp_chunk:
            # Providers stream a tool call without arguments as empty fragments (e.g. Anthropic sends args="").
            for tool_call in tmp_chunk.get_tool_calls():
                if not tool_call.args.strip():
                    tool_call.args = "{}"

            if not tmp_chunk.is_valid():
                raise ChatModelError("Failed to merge intermediate responses.")
            yield tmp_chunk

    def _merge_stream_chunks(self, chunks: list[ChatModelOutput]) -> ChatModelOutput:
        result = super()._merge_stream_chunks(chunks)
        for message in result.output:
            provider_id = message.meta.pop("langchain_provider_message_id", None)
            if provider_id is not None:
                message.meta["langchain_stream_id"] = message.id
                message.id = provider_id
        return result

    def _transform_output(self, response: LCModelResponse) -> ChatModelOutput:
        message = response["output"]
        usage_metadata: dict[str, Any] = getattr(message, "usage_metadata", None) or {}
        input_token_details: dict[str, int] = usage_metadata.get("input_token_details") or {}
        output_token_details: dict[str, int] = usage_metadata.get("output_token_details") or {}
        response_metadata: dict[str, Any] = message.response_metadata or {}
        output = to_beeai_messages([message])
        if provider_id := response.get("provider_message_id"):
            for part in output:
                part.meta["langchain_provider_message_id"] = provider_id
        return ChatModelOutput(
            output=output,
            output_structured=response["output_structured"],
            # Ollama reports "done_reason", OpenAI "finish_reason", Anthropic "stop_reason", Bedrock "stopReason".
            finish_reason=response_metadata.get("done_reason")
            or response_metadata.get("finish_reason")
            or response_metadata.get("stop_reason")
            or response_metadata.get("stopReason"),
            usage=ChatModelUsage(
                prompt_tokens=usage_metadata.get("input_tokens") or 0,
                completion_tokens=usage_metadata.get("output_tokens") or 0,
                total_tokens=usage_metadata.get("total_tokens") or 0,
                reasoning_tokens=output_token_details.get("reasoning") or 0,
                cached_prompt_tokens=input_token_details.get("cache_read") or 0,
                # langchain-anthropic reports cache writes by TTL and sets "cache_creation" to 0 then.
                cached_creation_tokens=input_token_details.get("cache_creation")
                or (input_token_details.get("ephemeral_5m_input_tokens") or 0)
                + (input_token_details.get("ephemeral_1h_input_tokens") or 0),
            )
            if usage_metadata
            else ChatModelUsage(),
        )

    async def clone(self) -> "LangChainChatModel":
        cloned = LangChainChatModel(
            self._model,
            parameters=self.parameters.model_copy(),
            cache=await self.cache.clone(),
            tool_call_fallback_via_response_format=self.tool_call_fallback_via_response_format,
            model_supports_tool_calling=self.model_supports_tool_calling,
            settings=self._settings.copy(),
            use_strict_model_schema=self.use_strict_model_schema,
            use_strict_tool_schema=self.use_strict_tool_schema,
            tool_choice_support=self._tool_choice_support.copy(),
            middlewares=self.middlewares.copy(),
            allow_parallel_tool_calls=self.allow_parallel_tool_calls,
            ignore_parallel_tool_calls=self.ignore_parallel_tool_calls,
            supports_top_level_unions=self.supports_top_level_unions,
            fix_invalid_tool_calls=self.fix_invalid_tool_calls,
            retry_on_empty_response=self.retry_on_empty_response,
            allow_prompt_caching=self.allow_prompt_caching,
        )
        return cloned
