# Copyright 2026 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import pytest

from beeai_framework.adapters.langchain.mappers.embedding import LangChainBeeAIEmbeddingModel
from beeai_framework.backend.types import EmbeddingModelOutput


class _RecordingEmbeddingModel:
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    async def create(self, values: list[str], **kwargs: Any) -> EmbeddingModelOutput:
        self.batch_sizes.append(len(values))
        return EmbeddingModelOutput(values=values, embeddings=[[float(len(value))] for value in values])


@pytest.mark.unit
def test_embed_documents_respects_batch_size() -> None:
    model = _RecordingEmbeddingModel()
    embedding = LangChainBeeAIEmbeddingModel(model, batch_size=2)  # type: ignore[arg-type]

    result = embedding.embed_documents(["a", "bb", "ccc", "dddd", "eeeee"])

    assert model.batch_sizes == [2, 2, 1]
    assert result == [[1.0], [2.0], [3.0], [4.0], [5.0]]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_aembed_documents_respects_batch_size() -> None:
    model = _RecordingEmbeddingModel()
    embedding = LangChainBeeAIEmbeddingModel(model, batch_size=2)  # type: ignore[arg-type]

    result = await embedding.aembed_documents(["a", "bb", "ccc", "dddd", "eeeee"])

    assert model.batch_sizes == [2, 2, 1]
    assert result == [[1.0], [2.0], [3.0], [4.0], [5.0]]
