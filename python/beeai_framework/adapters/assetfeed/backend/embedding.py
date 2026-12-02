# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import os
from typing import Any

from litellm import aembedding
from typing_extensions import Unpack

from beeai_framework.adapters.litellm import utils
from beeai_framework.adapters.litellm.embedding import LiteLLMEmbeddingModel, LiteLLMEmbeddingModelOutput
from beeai_framework.backend.constants import ProviderName
from beeai_framework.backend.embedding import EmbeddingModelKwargs
from beeai_framework.backend.types import EmbeddingModelInput, EmbeddingModelOutput, EmbeddingModelUsage
from beeai_framework.context import RunContext

ASSETFEED_API_BASE = "https://api.assetfeed.com/api/v1/models"
# The AssetFeed embeddings endpoint accepts at most 64 inputs per request.
ASSETFEED_MAX_BATCH_SIZE = 64


class AssetFeedEmbeddingModel(LiteLLMEmbeddingModel):
    """
    An embedding model for AssetFeed, leveraging LiteLLM.

    AssetFeed serves an OpenAI-compatible embeddings endpoint, so requests are routed
    through LiteLLM's OpenAI provider with the AssetFeed base URL. Inputs are sent in
    batches of up to 64.
    """

    @property
    def provider_id(self) -> ProviderName:
        return "assetfeed"

    def __init__(
        self,
        model_id: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        **kwargs: Unpack[EmbeddingModelKwargs],
    ) -> None:
        """
        Args:
            model_id: The model to use. Falls back to the ASSETFEED_EMBEDDING_MODEL environment
                variable, then to 'assetfeed/assetfeed-embed-v1'.
            api_key: The AssetFeed API key. Falls back to the ASSETFEED_API_KEY environment variable.
            base_url: The API base URL. Falls back to ASSETFEED_API_BASE, then to
                'https://api.assetfeed.com/api/v1/models'.
            **kwargs: Model options. ``settings={"dimensions": 512}`` selects 256, 512 or 1024 dimensions.
        """
        super().__init__(
            model_id if model_id else os.getenv("ASSETFEED_EMBEDDING_MODEL", "assetfeed/assetfeed-embed-v1"),
            provider_id="openai",
            **kwargs,
        )

        self._assert_setting_value("api_key", api_key, envs=["ASSETFEED_API_KEY"])
        self._assert_setting_value(
            "api_base",
            base_url,
            envs=["ASSETFEED_API_BASE"],
            aliases=["base_url"],
            allow_empty=True,
            fallback=ASSETFEED_API_BASE,
        )
        # LiteLLM's OpenAI route drops `dimensions` for unknown model names, so send it in the request body.
        if (dimensions := self._settings.pop("dimensions", None)) is not None:
            self._settings["extra_body"] = {**(self._settings.get("extra_body") or {}), "dimensions": dimensions}
        self._settings["extra_headers"] = utils.parse_extra_headers(
            self._settings.get("extra_headers"), os.getenv("ASSETFEED_API_HEADERS")
        )

    async def _create(self, input: EmbeddingModelInput, run: RunContext) -> EmbeddingModelOutput:
        litellm_input = self._transform_input(input)
        values: list[str] = litellm_input["input"]
        embeddings: list[list[float]] = []
        usage = EmbeddingModelUsage()
        responses: list[Any] = []

        for start in range(0, len(values), ASSETFEED_MAX_BATCH_SIZE):
            # pyrefly: ignore [not-async]
            response = await aembedding(**{**litellm_input, "input": values[start : start + ASSETFEED_MAX_BATCH_SIZE]})
            embeddings.extend([float(value) for value in item.get("embedding")] for item in response.data)
            if response.usage:
                usage.merge(EmbeddingModelUsage(**response.usage.model_dump()))
            responses.append(response)

        return LiteLLMEmbeddingModelOutput(values=input.values, embeddings=embeddings, usage=usage, response=responses)
