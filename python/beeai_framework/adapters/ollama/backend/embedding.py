# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import os

from typing_extensions import Unpack

from beeai_framework.adapters.litellm.embedding import LiteLLMEmbeddingModel
from beeai_framework.adapters.litellm.utils import parse_extra_headers
from beeai_framework.backend.constants import ProviderName
from beeai_framework.backend.embedding import EmbeddingModelKwargs


class OllamaEmbeddingModel(LiteLLMEmbeddingModel):
    @property
    def provider_id(self) -> ProviderName:
        return "ollama"

    def __init__(
        self,
        model_id: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        **kwargs: Unpack[EmbeddingModelKwargs],
    ) -> None:
        super().__init__(
            model_id if model_id else os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
            provider_id="openai",
            **kwargs,
        )

        self._assert_setting_value("api_key", api_key, envs=["OLLAMA_API_KEY"], fallback="ollama")
        self._assert_setting_value(
            "api_base",
            base_url,
            envs=["OLLAMA_API_BASE", "OLLAMA_BASE_URL"],
            fallback="http://localhost:11434",
            aliases=["base_url"],
        )
        # The TypeScript Ollama provider expects OLLAMA_BASE_URL to end in /api; accept that form too.
        self._settings["api_base"] = self._settings["api_base"].rstrip("/").removesuffix("/api")
        if not self._settings["api_base"].endswith("/v1"):
            self._settings["api_base"] += "/v1"

        self._settings["extra_headers"] = parse_extra_headers(
            self._settings.get("extra_headers"), os.getenv("OLLAMA_API_HEADERS")
        )
