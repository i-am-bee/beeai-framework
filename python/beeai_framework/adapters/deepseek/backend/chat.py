# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import os
from typing import Any, Unpack

from beeai_framework.adapters.litellm import LiteLLMChatModel, utils
from beeai_framework.backend.chat import ChatModelKwargs
from beeai_framework.backend.constants import ProviderName
from beeai_framework.backend.message import AssistantMessage
from beeai_framework.backend.types import ChatModelInput
from beeai_framework.logger import Logger

logger = Logger(__name__)


class DeepseekChatModel(LiteLLMChatModel):
    @property
    def provider_id(self) -> ProviderName:
        return "deepseek"

    def __init__(
        self,
        model_id: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        **kwargs: Unpack[ChatModelKwargs],
    ) -> None:
        super().__init__(
            # `deepseek-chat` and `deepseek-reasoner` were scheduled to be discontinued on 2026-07-24
            # https://api-docs.deepseek.com/updates
            model_id if model_id else os.getenv("DEEPSEEK_CHAT_MODEL", "deepseek-flash"),
            provider_id="deepseek",
            **kwargs,
        )

        self._assert_setting_value("api_key", api_key, envs=["DEEPSEEK_API_KEY"])
        self._assert_setting_value(
            "base_url", base_url, envs=["DEEPSEEK_API_BASE"], aliases=["api_base"], allow_empty=True
        )
        self._settings["extra_headers"] = utils.parse_extra_headers(
            self._settings.get("extra_headers"), os.getenv("DEEPSEEK_API_HEADERS")
        )

    def _transform_input(self, input: ChatModelInput) -> dict[str, Any]:
        params = super()._transform_input(input)

        # DeepSeek models think by default. In thinking mode, once tools are involved, the API rejects a request
        # whose assistant messages lack `reasoning_content` with a 400, so send each message's reasoning back
        # (an empty string when there is none). https://api-docs.deepseek.com/guides/thinking_mode
        if self.model_supports_tool_calling:
            sources = [message for message in input.messages if isinstance(message, AssistantMessage)]
            targets = [message for message in params["messages"] if message.get("role") == "assistant"]
            if len(sources) == len(targets):
                for source, target in zip(sources, targets, strict=True):
                    target["reasoning_content"] = source.reasoning

        # Thinking mode rejects a forced `tool_choice` ("required" or a named function) with a 400, so turn
        # thinking off for such a request unless the caller configured it.
        # https://api-docs.deepseek.com/api/create-chat-completion
        tool_choice = params.get("tool_choice")
        if (
            (tool_choice == "required" or isinstance(tool_choice, dict))
            and "thinking" not in params
            and "reasoning_effort" not in params
        ):
            params["thinking"] = {"type": "disabled"}

        return params
