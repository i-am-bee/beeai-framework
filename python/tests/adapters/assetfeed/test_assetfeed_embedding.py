# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from beeai_framework.adapters.assetfeed import AssetFeedEmbeddingModel
from beeai_framework.adapters.assetfeed.backend.embedding import ASSETFEED_API_BASE
from beeai_framework.backend.constants import BackendProviders
from beeai_framework.backend.embedding import EmbeddingModel


def _response(count: int, start: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        data=[{"embedding": [float(start + i), 0.5]} for i in range(count)],
        usage=SimpleNamespace(model_dump=lambda: {"prompt_tokens": count, "total_tokens": count}),
    )


@pytest.mark.unit
def test_provider_is_registered() -> None:
    provider = BackendProviders["AssetFeed"]
    assert provider.module == "assetfeed"
    assert "assetfeed" in provider.aliases


@pytest.mark.unit
@patch.dict(os.environ, {"ASSETFEED_API_KEY": "key"})
def test_defaults() -> None:
    model = AssetFeedEmbeddingModel()
    assert model.model_id == "assetfeed/assetfeed-embed-v1"
    assert model.provider_id == "assetfeed"
    assert model._settings["api_base"] == ASSETFEED_API_BASE
    assert model._settings["api_key"] == "key"


@pytest.mark.unit
@patch.dict(os.environ, {"ASSETFEED_API_KEY": "key"})
def test_from_name() -> None:
    model = EmbeddingModel.from_name("assetfeed:assetfeed/assetfeed-embed-v1")
    assert isinstance(model, AssetFeedEmbeddingModel)
    assert model.model_id == "assetfeed/assetfeed-embed-v1"


@pytest.mark.unit
@patch.dict(os.environ, {}, clear=True)
def test_requires_api_key() -> None:
    with pytest.raises(ValueError, match="ASSETFEED_API_KEY"):
        AssetFeedEmbeddingModel()


@pytest.mark.unit
@pytest.mark.asyncio
@patch.dict(os.environ, {"ASSETFEED_API_KEY": "key"})
async def test_batches_of_64() -> None:
    model = AssetFeedEmbeddingModel(settings={"dimensions": 512})
    mock = AsyncMock(side_effect=[_response(64), _response(1, start=64)])
    with patch("beeai_framework.adapters.assetfeed.backend.embedding.aembedding", mock):
        output = await model.create([f"text {i}" for i in range(65)])

    assert [len(call.kwargs["input"]) for call in mock.call_args_list] == [64, 1]
    assert mock.call_args_list[0].kwargs["model"] == "openai/assetfeed/assetfeed-embed-v1"
    assert mock.call_args_list[0].kwargs["api_base"] == ASSETFEED_API_BASE
    assert mock.call_args_list[0].kwargs["extra_body"] == {"dimensions": 512}
    assert "dimensions" not in mock.call_args_list[0].kwargs
    assert len(output.embeddings) == 65
    assert output.embeddings[64][0] == 64.0
    assert output.usage.prompt_tokens == 65


@pytest.mark.unit
@pytest.mark.asyncio
@patch.dict(os.environ, {"ASSETFEED_API_KEY": "key"})
async def test_http_request_shape() -> None:
    import httpx

    seen: list[httpx.Request] = []

    async def send(self: httpx.AsyncClient, request: httpx.Request, **kwargs: object) -> httpx.Response:
        seen.append(request)
        data = [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}]
        body = {"object": "list", "model": "m", "data": data, "usage": {"prompt_tokens": 1, "total_tokens": 1}}
        return httpx.Response(200, json=body, request=request)

    model = AssetFeedEmbeddingModel(settings={"dimensions": 512})
    with patch.object(httpx.AsyncClient, "send", send):
        await model.create(["hello"])

    assert str(seen[0].url) == "https://api.assetfeed.com/api/v1/models/embeddings"
    assert seen[0].headers["authorization"] == "Bearer key"
    body = json.loads(seen[0].content)
    assert body["model"] == "assetfeed/assetfeed-embed-v1"
    assert body["dimensions"] == 512
