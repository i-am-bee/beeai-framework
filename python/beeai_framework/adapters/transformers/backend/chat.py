# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import asyncio
import os
from collections.abc import AsyncGenerator
from typing import Any, Unpack, cast

from pydantic import BaseModel

try:
    import outlines
    import torch
    from outlines.inputs import Chat
    from outlines.types import JsonSchema
    from peft import PeftModel
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        PreTrainedTokenizerBase,
        StoppingCriteria,
        TextIteratorStreamer,
        set_seed,
    )
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "The Transformers adapter needs torch, peft and outlines, which beeai-framework does not install.\n"
        "Install the PyTorch build for your hardware (https://pytorch.org/get-started/locally/), then run "
        "'pip install \"beeai-framework[transformers]\" peft outlines'."
    ) from e

from beeai_framework.adapters.litellm.utils import to_strict_json_schema
from beeai_framework.adapters.transformers.backend._utils import (
    CustomStoppingCriteria,
    get_do_sample,
    get_num_beams,
)
from beeai_framework.backend.chat import ChatModel, ChatModelKwargs
from beeai_framework.backend.constants import ProviderName
from beeai_framework.backend.message import (
    AssistantMessage,
    MessageTextContent,
    ToolMessage,
)
from beeai_framework.backend.types import (
    ChatModelInput,
    ChatModelOutput,
    ChatModelParameters,
)
from beeai_framework.backend.utils import parse_broken_json
from beeai_framework.context import RunContext
from beeai_framework.logger import Logger
from beeai_framework.tools.tool import AnyTool, Tool
from beeai_framework.utils.dicts import (
    exclude_none,
)
from beeai_framework.utils.models import is_pydantic_model
from beeai_framework.utils.strings import to_json

logger = Logger(__name__)


class TransformersChatModel(ChatModel):
    """
    Represents a Transformers-based chat model for processing and responding to conversational inputs.

    This class is built upon the Hugging Face Transformers library and integrates with a local
    pre-trained language models and tokenizer utilities. It is designed to handle conversion of
    structured chat input into the language model's input format, generate responses, and optionally
    support streaming of the output for applications requiring incremental response delivery.
    The class also allows for the integration of QLoRA adapters to enable fine-tuned models.
    """

    def __init__(
        self,
        model_id: str | None = None,
        *,
        qlora_adapter_id: str | None = None,
        hf_token: str | None = None,
        tokenizer_kwargs: dict[str, Any] | None = None,
        model_kwargs: dict[str, Any] | None = None,
        qlora_kwargs: dict[str, Any] | None = None,
        **kwargs: Unpack[ChatModelKwargs],
    ) -> None:
        super().__init__(**kwargs)
        hf_token = hf_token or os.getenv("HF_TOKEN", None)
        self._model_id = (
            model_id if model_id else os.getenv("TRANSFORMERS_CHAT_MODEL", "ibm-granite/granite-3.3-8b-instruct")
        )
        # AutoTokenizer.from_pretrained is typed as TokenizersBackend | None in transformers 5.x,
        # but at runtime returns a PreTrainedTokenizerBase subclass.
        self.tokenizer = cast(
            PreTrainedTokenizerBase,
            AutoTokenizer.from_pretrained(model_id, token=hf_token, **(tokenizer_kwargs or {})),
        )
        model_base = AutoModelForCausalLM.from_pretrained(
            self._model_id,
            device_map="auto",
            token=hf_token,
            **(model_kwargs or {}),
        )
        self._model: Any = (
            model_base
            if qlora_adapter_id is None
            else PeftModel.from_pretrained(
                model_base, qlora_adapter_id, device_map="auto", token=hf_token, **(qlora_kwargs or {})
            )
        )
        self._model.eval()
        self._model_structured = outlines.from_transformers(self._model, self.tokenizer)  # type: ignore

        # Determine device for first layer, fallback if not available
        if hasattr(self._model, "hf_device_map") and isinstance(self._model.hf_device_map, dict):
            first_layer_name = next(iter(self._model.hf_device_map.keys()))
            self._device_first_layer = self._model.hf_device_map[first_layer_name]
        else:
            self._device_first_layer = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @classmethod
    def get_default_parameters(cls) -> ChatModelParameters:
        # Leaves `temperature` unset, so `_get_model_output` can tell the implicit 0 from a chosen one
        return ChatModelParameters()

    @property
    def model_id(self) -> str:
        """The ID for Causal Language Model at https://huggingface.co/models."""
        return self._model_id

    @property
    def provider_id(self) -> ProviderName:
        return "transformers"

    async def _create(
        self,
        input: ChatModelInput,
        run: RunContext,
    ) -> ChatModelOutput:
        model_output, model_output_structured = await self._get_model_output(input, streamer=None)
        logger.debug(f"Inference response output:\n{model_output}")
        return ChatModelOutput(output=[AssistantMessage(model_output)], output_structured=model_output_structured)

    async def _create_stream(
        self,
        input: ChatModelInput,
        run: RunContext,
    ) -> AsyncGenerator[ChatModelOutput]:
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        _, model_output_structured = await self._get_model_output(input, streamer)

        for chunk in streamer:
            if len(chunk) > 0:
                yield ChatModelOutput(output=[AssistantMessage(chunk)])

        if input.response_format:
            yield ChatModelOutput(output=[], output_structured=model_output_structured)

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
                                {
                                    "tool_call_id": content.tool_call_id,
                                    "result": content.result,
                                },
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
                # TODO: might incorrectly handle some non-text messages
                messages.append({"role": message.role, "content": message.text})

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

        tool_choice: dict[str, Any] | str | AnyTool | None = input.tool_choice
        if input.tool_choice == "none" and input.tool_choice not in self._tool_choice_support:
            tool_choice = None
            tools = []
        elif input.tool_choice == "auto" and input.tool_choice not in self._tool_choice_support:
            tool_choice = None
        elif isinstance(input.tool_choice, Tool) and "single" in self._tool_choice_support:
            tool_choice = {
                "type": "function",
                "function": {"name": input.tool_choice.name},
            }
        elif input.tool_choice not in self._tool_choice_support:
            tool_choice = None

        if input.response_format:
            tools = []
            tool_choice = None

        return {
            "model": f"{self.provider_id}/{self.model_id}",
            "messages": messages,
            "tools": tools if tools else None,
            "response_format": (self._format_response_model(input.response_format) if input.response_format else None),
            "max_retries": 0,
            "tool_choice": tool_choice if tools else None,
            "parallel_tool_calls": (bool(input.parallel_tool_calls) if tools else None),
        }

    def _resolve_parameters(self, input: ChatModelInput) -> ChatModelParameters:
        # Values set on the call win over the model-level `parameters`, which win over the defaults.
        return ChatModelParameters(
            **(
                self.parameters.model_dump(exclude_unset=True, exclude_none=True)
                | input.model_dump(
                    # pyrefly: ignore [no-matching-overload]
                    include=set(ChatModelParameters.model_fields),
                    exclude_unset=True,
                    exclude_none=True,
                )
            )
        )

    def _get_stopping_criteria(self, stop_sequences: list[str] | None, prompt_tokens: int) -> list[StoppingCriteria]:
        return (
            [
                CustomStoppingCriteria(
                    self.tokenizer.encode(stop_word, add_prefix_space=False),
                    prompt_tokens,
                )
                for stop_word in stop_sequences
            ]
            if stop_sequences is not None
            else []
        )

    async def _get_model_output(
        self, input: ChatModelInput, streamer: TextIteratorStreamer | None
    ) -> tuple[str, Any | None]:
        llm_input = self._transform_input(input)
        # apply_chat_template with return_dict=True returns a BatchEncoding (dict-like) at runtime,
        # but the static type covers many shapes (list, str, dict). Cast for indexing.
        inputs: Any = self.tokenizer.apply_chat_template(
            llm_input["messages"],
            tools=llm_input["tools"],
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            add_generation_prompt=True,
        )
        prompt_tokens = inputs["input_ids"].shape[1]
        inputs_on_device = {k: v.to(self._device_first_layer) for k, v in inputs.items()}

        params = self._resolve_parameters(input)
        if params.seed is not None:
            set_seed(params.seed)

        kwargs = {
            "streamer": streamer,
            "max_new_tokens": params.max_tokens,
            "temperature": params.temperature,
            "top_k": params.top_k,
            "top_p": params.top_p,
            "num_beams": get_num_beams(params),
            "frequency_penalty": params.frequency_penalty,
            "presence_penalty": params.presence_penalty,
            "do_sample": get_do_sample(params),
            "stopping_criteria": self._get_stopping_criteria(params.stop_sequences, prompt_tokens),
        }
        if kwargs["do_sample"] and "temperature" not in params.model_fields_set:
            # Sampling was turned on by `top_p`, `top_k` or `n`: Transformers raises for a temperature of 0
            del kwargs["temperature"]
        if input.response_format:
            generator = outlines.Generator(
                self._model_structured,
                JsonSchema(
                    input.response_format
                    if isinstance(input.response_format, dict)
                    else input.response_format.model_json_schema(mode="serialization")
                ),
            )
            model_output = await asyncio.to_thread(
                generator,  # type: ignore
                Chat(llm_input["messages"]),
                **kwargs,
            )
            # pyrefly: ignore [bad-argument-type]
            model_parsed_output = parse_broken_json(model_output)
            if is_pydantic_model(input.response_format):
                model_parsed_output = input.response_format.model_validate(model_parsed_output)
            # pyrefly: ignore [bad-return]
            return model_output, model_parsed_output
        else:
            model_output = await asyncio.to_thread(
                self._model.generate,
                **inputs_on_device,
                **kwargs,
            )
            generated_tokens = model_output[0, prompt_tokens:]
            # tokenizer.decode is typed as list[str] | str but returns str when given a 1-D tensor.
            generated_text = cast(str, self.tokenizer.decode(generated_tokens, skip_special_tokens=True))
            return generated_text, None

    def _format_tool_model(self, model: type[BaseModel]) -> dict[str, Any]:
        return to_strict_json_schema(model) if self.use_strict_tool_schema else model.model_json_schema()

    def _format_response_model(self, model: type[BaseModel] | dict[str, Any]) -> type[BaseModel] | dict[str, Any]:
        if isinstance(model, dict) and model.get("type") in [
            "json_schema",
            "json_object",
        ]:
            return model

        json_schema = (
            {
                "schema": (to_strict_json_schema(model) if self.use_strict_tool_schema else model),
                "name": "schema",
                "strict": self.use_strict_model_schema,
            }
            if isinstance(model, dict)
            else {
                "schema": (to_strict_json_schema(model) if self.use_strict_tool_schema else model.model_json_schema()),
                "name": model.__name__,
                "strict": self.use_strict_model_schema,
            }
        )

        return {"type": "json_schema", "json_schema": json_schema}
