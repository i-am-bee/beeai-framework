# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0
import contextlib
import math
import os
import re
from abc import ABC
from collections.abc import AsyncGenerator
from itertools import chain
from typing import Any, Self

from beeai_framework.utils.funcs import safe_invoke

if not os.getenv("LITELLM_LOCAL_MODEL_COST_MAP", None):
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

import litellm
from litellm import (
    ModelResponse,
    ModelResponseStream,
    acompletion,
    cost_per_token,
    get_supported_openai_params,
)
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.types.utils import StreamingChoices
from pydantic import BaseModel
from typing_extensions import Unpack

from beeai_framework.adapters.litellm.utils import (
    fix_double_escaped_tool_calls,
    fix_empty_tool_calls,
    litellm_debug,
    parse_chat_model_usage,
    process_structured_output,
    to_strict_json_schema,
)
from beeai_framework.backend.chat import (
    ChatModel,
    ChatModelKwargs,
)
from beeai_framework.backend.errors import ChatModelError
from beeai_framework.backend.message import (
    AnyMessage,
    AssistantMessage,
    AssistantMessageContent,
    MessageReasoningContent,
    MessageTextContent,
    MessageToolCallContent,
    ToolMessage,
)
from beeai_framework.backend.types import (
    ChatModelCost,
    ChatModelInput,
    ChatModelOutput,
    ChatModelParameters,
    ChatModelUsage,
)
from beeai_framework.context import RunContext
from beeai_framework.logger import Logger
from beeai_framework.tools.tool import AnyTool, Tool
from beeai_framework.utils.dicts import exclude_keys, exclude_none, include_keys, set_attr_if_none
from beeai_framework.utils.models import update_model
from beeai_framework.utils.strings import is_valid_unicode_escape_sequence, to_json

logger = Logger(__name__)

_DEFAULT_TIMEOUT_FALLBACK = 600.0

# Claude models that answer a forced `tool_choice` (`any` / `tool`) with an HTTP 400. Matched anywhere in the id, so
# dated snapshots and the Bedrock / Vertex spellings are covered while `claude-opus-5` / `claude-sonnet-5` are not.
# The lookahead keeps the date of a snapshot such as `claude-fable-5-20261101` from being read as a minor version.
_CLAUDE_WITHOUT_FORCED_TOOL_CHOICE = re.compile(r"claude-(?:(?:opus|sonnet)-5-[56]|(?:fable|mythos)-5-[12])(?!\d)")

# Claude models that answer any `temperature` other than 1 with a 400: Opus 4.7+, Sonnet 5+, Haiku 5+, Fable, Mythos.
# Also matches Bedrock (`anthropic.claude-sonnet-5-v1:0`) and Vertex AI (`claude-opus-5-5@...`) model IDs.
_CLAUDE_WITHOUT_SAMPLING_PARAMS = re.compile(
    r"claude-(?:fable|mythos|opus-4-[7-9]|(?:opus|sonnet|haiku)-(?:[5-9]|\d\d))"
)


def _parse_timeout_env() -> float:
    """Parse BEEAI_DEFAULT_REQUEST_TIMEOUT from the environment.

    Uses float() so values like "300.5" are accepted.  Rejects non-finite
    values (nan, inf) and non-positive values.  Falls back to the built-in
    default and logs a warning when the value cannot be parsed.
    """
    raw = os.getenv("BEEAI_DEFAULT_REQUEST_TIMEOUT")
    if raw is None:
        return _DEFAULT_TIMEOUT_FALLBACK
    try:
        value = float(raw)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("timeout must be a finite positive number")
        return value
    except (ValueError, TypeError):
        logger.warning(
            f"Ignoring invalid BEEAI_DEFAULT_REQUEST_TIMEOUT={raw!r}; "
            f"falling back to {_DEFAULT_TIMEOUT_FALLBACK}s. "
            "The value must be a finite positive number (int or float)."
        )
        return _DEFAULT_TIMEOUT_FALLBACK


# Maximum time (in seconds) to wait for a chat model response before raising a timeout error.
# Without an explicit timeout the framework would depend on LiteLLM's upstream default, which it
# does not control — and in some configurations a hung backend can block indefinitely.  Setting the
# value explicitly ensures every request terminates. Can be overridden per model instance via
# `settings={"timeout": <seconds>}`, or by setting the BEEAI_DEFAULT_REQUEST_TIMEOUT
# environment variable before importing this module (the value is read once at import time).
DEFAULT_REQUEST_TIMEOUT_SECONDS: float = _parse_timeout_env()


class LiteLLMChatModel(ChatModel, ABC):
    @property
    def model_id(self) -> str:
        return self._model_id

    def __init__(
        self,
        model_id: str,
        *,
        provider_id: str,
        **kwargs: Unpack[ChatModelKwargs],
    ) -> None:
        super().__init__(**kwargs)
        self._model_id = model_id
        self._litellm_provider_id = provider_id
        self.supported_params = get_supported_openai_params(model=self.model_id, custom_llm_provider=provider_id) or []
        # drop any unsupported parameters that were passed in
        litellm.drop_params = True
        # disable LiteLLM caching in favor of our own
        litellm.disable_cache()

    @property
    def _rejects_forced_tool_choice(self) -> bool:
        return bool(_CLAUDE_WITHOUT_FORCED_TOOL_CHOICE.search(self.model_id.lower()))

    def _avoid_forced_tool_choice(self, kwargs: ChatModelKwargs) -> None:
        """Stop advertising `required` / `single` tool choice for Claude models that reject it.

        `ChatModel` then asks for the tool call through the response format, which `_send_as_output_config` sends
        as Anthropic's structured outputs.
        """
        if not self._rejects_forced_tool_choice:
            return
        if kwargs.get("tool_choice_support") is None:
            self._tool_choice_support.discard("required")
            self._tool_choice_support.discard("single")

        # LiteLLM drops `output_config` (and falls back to a forced tool call) for models it does not know
        name = self.model_id.removeprefix("anthropic/")
        # (also when LiteLLM's remote model map lists it without the capability: merge the flag, keep its pricing)
        known = [key for key in (name, f"{self._litellm_provider_id}/{name}") if key in litellm.model_cost]
        if not known:
            litellm.register_model(
                {name: {"litellm_provider": self._litellm_provider_id, "mode": "chat", "supports_output_config": True}}
            )
        else:
            for key in known:
                if not litellm.model_cost[key].get("supports_output_config"):
                    litellm.register_model({key: {**litellm.model_cost[key], "supports_output_config": True}})

    def _send_as_output_config(self, input: ChatModelInput, params: dict[str, Any]) -> None:
        """Replace the `response_format` of a model that rejects forced tool use with `output_config.format`."""
        if not (self._rejects_forced_tool_choice and input.response_format):
            return
        output_format = AnthropicConfig().map_response_format_to_anthropic_output_format(params.get("response_format"))
        if output_format:
            params.pop("response_format", None)
            params["output_config"] = {**(params.get("output_config") or {}), "format": dict(output_format)}

    def _unset_implicit_temperature(self, kwargs: ChatModelKwargs) -> None:
        """Forget the `temperature=0` default, keeping a temperature the caller passed in `parameters`."""
        parameters = ChatModelParameters()
        update_model(parameters, sources=[kwargs.get("parameters")])
        self.parameters = parameters

    def _drop_implicit_temperature(self, input: ChatModelInput, params: dict[str, Any]) -> None:
        """Remove a `temperature` nobody asked for when the request also sets `top_p`, `reasoning_effort` or `thinking`,
        or when the model rejects sampling parameters altogether.

        Anthropic models reject `temperature` next to `top_p` and require 1 when thinking is on.
        """
        temperature_is_explicit = (
            "temperature" in input.model_fields_set
            or "temperature" in self.parameters.model_fields_set
            or "temperature" in self._settings
        )
        if not temperature_is_explicit and (
            any(key in params for key in ("top_p", "reasoning_effort", "thinking"))
            or _CLAUDE_WITHOUT_SAMPLING_PARAMS.search(self.model_id.lower())
        ):
            params.pop("temperature", None)

    async def _create(
        self,
        input: ChatModelInput,
        run: RunContext,
    ) -> ChatModelOutput:
        litellm_input = self._transform_input(input) | {"stream": False}
        litellm_input.setdefault("timeout", DEFAULT_REQUEST_TIMEOUT_SECONDS)
        # pyrefly: ignore [not-callable]
        raw = await acompletion(**litellm_input)
        response_output = self._transform_output(raw)
        if not response_output.is_valid():
            fix_empty_tool_calls(response_output)
            fix_double_escaped_tool_calls(response_output.get_tool_calls())

        if not response_output.is_valid():
            raise ChatModelError(
                "Response could not be produced because it is invalid.", context={"output": response_output}
            )

        if input.response_format and not response_output.output_structured:
            text = response_output.get_text_content()
            response_output.output_structured = process_structured_output(
                input.response_format if input.validate_response_format else None, text
            )

        logger.debug(f"Inference response output:\n{response_output}")
        return response_output

    # pyrefly: ignore [bad-param-name-override]
    async def _create_stream(self, input: ChatModelInput, _: RunContext) -> AsyncGenerator[ChatModelOutput]:
        litellm_input = self._transform_input(input) | {"stream": True}
        set_attr_if_none(litellm_input, ["stream_options", "include_usage"], value=True)
        litellm_input.setdefault("timeout", DEFAULT_REQUEST_TIMEOUT_SECONDS)
        # pyrefly: ignore [not-callable]
        response = await acompletion(**litellm_input)

        text = ""
        is_empty = True
        last_chunk: ChatModelOutput | None = None
        # Closing this generator does not close LiteLLM's stream, so without this the provider keeps generating.
        async with contextlib.aclosing(response):
            async for _chunk in response:
                is_empty = False
                new_chunk = self._transform_output(_chunk)

                if last_chunk is None:
                    last_chunk = new_chunk
                else:
                    last_chunk.merge(new_chunk)

                if not is_valid_unicode_escape_sequence(last_chunk.get_text_content()):
                    continue

                if input.stream_partial_tool_calls or last_chunk.is_valid():
                    text += last_chunk.get_text_content()
                    yield last_chunk
                    last_chunk = None

        if is_empty:
            # TODO: issue https://github.com/BerriAI/litellm/issues/8868
            raise ChatModelError("Stream response is empty.")

        if last_chunk:
            fix_empty_tool_calls(last_chunk)
            fix_double_escaped_tool_calls(last_chunk.get_tool_calls())
            if last_chunk.is_valid():
                text += last_chunk.get_text_content()
                yield last_chunk
                last_chunk = None
            else:
                raise ChatModelError(
                    "Response could not be produced because it is invalid.", context={"output": last_chunk}
                )

        if input.response_format:
            output_structured = process_structured_output(
                input.response_format if input.validate_response_format else None, text
            )
            # Keep the provider's finish_reason (e.g. "length"): a "stop" here would replace it when chunks are merged.
            yield ChatModelOutput(output=[], output_structured=output_structured)

    def _transform_input(self, input: ChatModelInput) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        for message in input.messages:
            if isinstance(message, ToolMessage):
                for content in message.content:
                    new_msg = (
                        {
                            "tool_call_id": content.tool_call_id,
                            "role": "tool",
                            "name": content.tool_name,
                            "content": content.result,
                        }
                        if self.model_supports_tool_calling
                        else {
                            "role": "assistant",
                            "content": to_json(
                                {"tool_call_id": content.tool_call_id, "result": content.result},
                                indent=2,
                                sort_keys=False,
                            ),
                        }
                    )
                    messages.append(new_msg)

            elif isinstance(message, AssistantMessage):
                msg_text_content = [t.model_dump() for t in message.get_text_messages()]
                msg_tool_calls = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "arguments": call.args,
                            "name": call.tool_name,
                        },
                    }
                    for call in message.get_tool_calls()
                ]

                new_msg = (
                    {
                        "role": "assistant",
                        "content": msg_text_content or None,
                        "tool_calls": msg_tool_calls or None,
                        "thinking_blocks": message.meta.get("thinking_blocks"),
                    }
                    if self.model_supports_tool_calling
                    else {
                        "role": "assistant",
                        "content": [
                            *msg_text_content,
                            *[
                                MessageTextContent(text=to_json(t, indent=2, sort_keys=False)).model_dump()
                                for t in msg_tool_calls
                            ],
                        ]
                        or None,
                    }
                )

                messages.append(exclude_none(new_msg))
            else:
                messages.append(message.to_plain())

        tools = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": self._format_tool_model(tool.input_schema),
                    "strict": self.use_strict_tool_schema,
                },
            }
            for tool in input.tools or []
        ]

        settings = exclude_keys(
            self._settings | input.model_dump(exclude_unset=True),
            {
                *self.supported_params,
                "signal",
                "model",
                "messages",
                "tools",
                "supports_top_level_unions",
                "validate_response_format",
                "stream_partial_tool_calls",
                "fallback_tool",
                # translated to the provider's own name below
                "stop_sequences",
            },
        )
        params = include_keys(
            input.model_dump(exclude_none=True)  # get all parameters with default values
            | self._settings  # get constructor overrides
            | self.parameters.model_dump(exclude_unset=True)  # get default parameters
            | input.model_dump(exclude_none=True, exclude_unset=True),  # get custom manually set parameters
            set(self.supported_params),
        )

        # LiteLLM (and the OpenAI-compatible providers behind it) names stop words `stop`,
        # while the framework models them as `stop_sequences`. Without the translation the
        # sequences never reach the provider.
        stop_sequences = input.stop_sequences if input.stop_sequences is not None else self.parameters.stop_sequences
        if stop_sequences and "stop" in self.supported_params:
            params["stop"] = stop_sequences

        tool_choice: dict[str, Any] | str | AnyTool | None = input.tool_choice
        if input.tool_choice == "none" and input.tool_choice not in self._tool_choice_support:
            tool_choice = None
            tools = []
        elif input.tool_choice == "auto" and input.tool_choice not in self._tool_choice_support:
            tool_choice = None
        elif isinstance(input.tool_choice, Tool) and "single" in self._tool_choice_support:
            tool_choice = {"type": "function", "function": {"name": input.tool_choice.name}}
        elif input.tool_choice not in self._tool_choice_support:
            tool_choice = None

        if input.response_format:
            tools = []
            tool_choice = None

        if not self.allow_prompt_caching:
            attr = "cache_control_injection_points"
            params.pop(attr, None)
            settings.pop(attr, None)

        return exclude_none(
            exclude_none(settings)
            | exclude_none(params)
            | {
                "model": f"{self._litellm_provider_id}/{self.model_id}",
                "messages": messages,
                "tools": tools if tools else None,
                "response_format": self._format_response_model(input.response_format)
                if input.response_format
                else None,
                "max_retries": 0,
                "tool_choice": tool_choice if tools else None,
                "parallel_tool_calls": bool(input.parallel_tool_calls) if tools else None,
            }
        )

    def _transform_output(self, chunk: ModelResponse | ModelResponseStream) -> ChatModelOutput:
        model = chunk.get("model")
        usage = chunk.get("usage")
        choice = chunk.choices[0] if chunk.choices else None
        finish_reason = choice.finish_reason if choice else None
        update = (choice.delta if isinstance(choice, StreamingChoices) else choice.message) if choice else None

        cost: ChatModelCost = ChatModelCost()
        with contextlib.suppress(Exception):
            if usage:
                prompt_tokens_cost_usd, completion_tokens_cost_usd = cost_per_token(
                    model=model,
                    custom_llm_provider=self._litellm_provider_id,
                    prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens,
                    usage_object=usage,
                )
                cost = ChatModelCost(
                    prompt_tokens_usd=prompt_tokens_cost_usd,
                    completion_tokens_cost_usd=completion_tokens_cost_usd,
                    total_cost_usd=prompt_tokens_cost_usd + completion_tokens_cost_usd,
                )

        # A LiteLLM proxy reports the cost it computed in the `x-litellm-response-cost` header,
        # which litellm exposes via `_hidden_params`, not as a response attribute. Read it outside
        # the block above: `cost_per_token()` raises for any model missing from litellm's local
        # price map, which is routine when a non-OpenAI model is served through `provider_id="openai"`.
        hidden_params = getattr(chunk, "_hidden_params", None) or {}
        if (response_cost := hidden_params.get("response_cost")) is not None:
            with contextlib.suppress(TypeError, ValueError):
                cost.total_cost_usd = float(response_cost)

        output: list[AnyMessage] = []
        if update:
            reasoning_content = getattr(update, "reasoning_content", None)
            text = update.content
            tool_calls = getattr(update, "tool_calls", None)

            # Anthropic requires `thinking_blocks` (with cryptographic signatures) to be sent back
            # in conversation history; without them LiteLLM silently disables thinking on follow-up turns
            meta = None
            if (
                (thinking_blocks := getattr(update, "thinking_blocks", None))
                and isinstance(thinking_blocks, list)
                # Streaming deltas carry partial blocks without signatures - filter those out.
                # A `redacted_thinking` block has no signature (its `data` is the encrypted thinking) and must be kept.
                and (
                    complete_thinking_blocks := [
                        b for b in thinking_blocks if b.get("signature") or b.get("type") == "redacted_thinking"
                    ]
                )
            ):
                meta = {"thinking_blocks": complete_thinking_blocks}

            parts: list[AssistantMessageContent] = []
            if reasoning_content:
                parts.append(MessageReasoningContent(text=reasoning_content))
            if tool_calls:
                parts.extend(
                    MessageToolCallContent(
                        id=call.id or "",
                        tool_name=call.function.name or "",
                        args=call.function.arguments,
                    )
                    for call in tool_calls
                )
            if text is not None:
                parts.append(MessageTextContent(text=text))
            output = [AssistantMessage(parts, id=chunk.id, meta=meta)] if parts or meta else []

        return ChatModelOutput(
            output=output,
            # Will be set later
            output_structured=None,
            finish_reason=finish_reason,
            usage=parse_chat_model_usage(usage) if usage else ChatModelUsage(),
            cost=cost,
        )

    def _format_tool_model(self, model: type[BaseModel]) -> dict[str, Any]:
        return to_strict_json_schema(model) if self.use_strict_tool_schema else model.model_json_schema()

    def _format_response_model(self, model: type[BaseModel] | dict[str, Any]) -> type[BaseModel] | dict[str, Any]:
        if isinstance(model, dict) and model.get("type") in ["json_schema", "json_object"]:
            return model

        strict = self.use_strict_model_schema

        json_schema = (
            {
                "schema": to_strict_json_schema(model) if strict else model,
                "name": "schema",
                "strict": strict,
            }
            if isinstance(model, dict)
            else {
                "schema": to_strict_json_schema(model) if strict else model.model_json_schema(),
                "name": model.__name__,
                "strict": strict,
            }
        )

        return {"type": "json_schema", "json_schema": json_schema}

    async def clone(self) -> Self:
        cloned: Self = safe_invoke(self.__class__)(
            model_id=self.model_id,
            provider_id=self._litellm_provider_id,
            parameters=self.parameters.model_copy(),
            cache=await self.cache.clone() if self.cache else None,
            tool_call_fallback_via_response_format=self.tool_call_fallback_via_response_format,
            model_supports_tool_calling=self.model_supports_tool_calling,
            use_strict_model_schema=self.use_strict_model_schema,
            use_strict_tool_schema=self.use_strict_tool_schema,
            middlewares=self.middlewares.copy(),
            tool_choice_support=self._tool_choice_support.copy(),
            settings=self._settings.copy(),
            allow_parallel_tool_calls=self.allow_parallel_tool_calls,
            ignore_parallel_tool_calls=self.ignore_parallel_tool_calls,
            supports_top_level_unions=self.supports_top_level_unions,
            fix_invalid_tool_calls=self.fix_invalid_tool_calls,
            retry_on_empty_response=self.retry_on_empty_response,
            allow_prompt_caching=self.allow_prompt_caching,
            # The OpenAI and Ollama adapters pick the LiteLLM provider from it.
            text_completion=self._litellm_provider_id == "text-completion-openai",
            **self._settings,
        )
        return cloned

    def _assert_setting_value(
        self,
        name: str,
        value: Any | None = None,
        *,
        display_name: str | None = None,
        aliases: list[str] | None = None,
        envs: list[str],
        fallback: str | None = None,
        allow_empty: bool = False,
    ) -> None:
        aliases = aliases or []
        assert aliases is not None

        value = value or self._settings.get(name)
        if not value:
            value = next(
                chain(
                    (self._settings[alias] for alias in aliases if self._settings.get(alias)),
                    (os.environ[env] for env in envs if os.environ.get(env)),
                ),
                fallback,
            )

        for alias in aliases:
            self._settings[alias] = None

        if not value and not allow_empty:
            raise ValueError(
                f"Setting {display_name or name} is required for {type(self).__name__}. "
                f"Either pass the {display_name or name} explicitly or set one of the "
                f"following environment variables: {', '.join(envs)}."
            )

        self._settings[name] = value or None


litellm_debug(False)
