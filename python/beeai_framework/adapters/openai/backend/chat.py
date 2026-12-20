# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0
import contextlib
import os
from typing import Any

from typing_extensions import Unpack

from beeai_framework.adapters.litellm import utils
from beeai_framework.adapters.litellm.chat import LiteLLMChatModel, litellm
from beeai_framework.backend.chat import ChatModelKwargs
from beeai_framework.backend.constants import ProviderName
from beeai_framework.backend.types import ChatModelInput
from beeai_framework.logger import Logger

logger = Logger(__name__)

_GPT_6_LUNA = "gpt-6-luna"
_GPT_6_LUNA_MODEL_INFO = {
    "cache_creation_input_token_cost": 0.000000125,
    "cache_creation_input_token_cost_above_272k_tokens": 0.00000025,
    "cache_read_input_token_cost": 0.00000001,
    "cache_read_input_token_cost_above_272k_tokens": 0.00000002,
    "default_reasoning_effort": "medium",
    "input_cost_per_token": 0.0000001,
    "input_cost_per_token_above_272k_tokens": 0.0000002,
    "litellm_provider": "openai",
    "max_input_tokens": 922_000,
    "max_output_tokens": 128_000,
    "max_tokens": 128_000,
    "mode": "chat",
    "output_cost_per_token": 0.0000005,
    "output_cost_per_token_above_272k_tokens": 0.00000075,
    "supported_endpoints": ["/v1/chat/completions", "/v1/responses"],
    "supported_modalities": ["text", "image"],
    "supported_output_modalities": ["text"],
    "supports_function_calling": True,
    "supports_native_streaming": True,
    "supports_none_reasoning_effort": True,
    "supports_prompt_caching": True,
    "supports_reasoning": True,
    "supports_response_schema": True,
    "supports_system_messages": True,
    "supports_tool_choice": True,
    "supports_vision": True,
    "supports_xhigh_reasoning_effort": True,
}


class OpenAIChatModel(LiteLLMChatModel):
    """
    A chat model implementation for the OpenAI provider, leveraging LiteLLM.
    """

    @property
    def provider_id(self) -> ProviderName:
        """The provider ID for OpenAI."""
        return "openai"

    def __init__(
        self,
        model_id: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        text_completion: bool | None = False,
        **kwargs: Unpack[ChatModelKwargs],
    ) -> None:
        """
        Initializes the OpenAIChatModel.

        Args:
            model_id: The ID of the OpenAI model to use. If not provided,
                it falls back to the OPENAI_CHAT_MODEL environment variable,
                and then defaults to 'gpt-6-luna'.
            **kwargs: A dictionary of settings to configure the provider.
        """
        resolved_model_id = model_id if model_id else os.getenv("OPENAI_CHAT_MODEL", _GPT_6_LUNA)
        if resolved_model_id == _GPT_6_LUNA and resolved_model_id not in litellm.model_cost:
            litellm.register_model({resolved_model_id: _GPT_6_LUNA_MODEL_INFO})

        super().__init__(
            resolved_model_id,
            provider_id="text-completion-openai" if text_completion else "openai",
            **kwargs,
        )
        self._assert_setting_value("api_key", api_key, envs=["OPENAI_API_KEY"])
        self._assert_setting_value(
            "base_url", base_url, envs=["OPENAI_API_BASE"], aliases=["api_base"], allow_empty=True
        )

        if self._settings.get("base_url") and kwargs.get("tool_choice_support") is None:
            with contextlib.suppress(KeyError):
                self._tool_choice_support.remove("required")

        self._settings["extra_headers"] = utils.parse_extra_headers(
            self._settings.get("extra_headers"), os.getenv("OPENAI_API_HEADERS")
        )
        if kwargs.get("supports_top_level_unions") is None:
            self.supports_top_level_unions = False

    def _transform_input(self, input: ChatModelInput) -> dict[str, Any]:
        params = super()._transform_input(input)
        if (
            self.model_id == _GPT_6_LUNA
            and self._settings.get("base_url")
            and params.get("tools")
            and "reasoning_effort" not in params
        ):
            # Chat Completions supports tools for gpt-6-luna only with reasoning disabled. On OpenAI's own endpoint
            # LiteLLM sends such requests to the Responses API instead; with a custom base URL it does not.
            params["reasoning_effort"] = "none"
        return params
