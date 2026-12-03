# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import pytest

from beeai_framework.adapters.ollama import OllamaChatModel, OllamaEmbeddingModel
from beeai_framework.adapters.openai import OpenAIEmbeddingModel


@pytest.mark.unit
def test_embedding_model_does_not_share_the_settings_dict(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two models built from one settings template must not share (or mutate) that dict."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)

    template: dict[str, Any] = {"dimensions": 512}
    first = OpenAIEmbeddingModel("text-embedding-3-small", settings=template, api_key="key-one")
    second = OpenAIEmbeddingModel("text-embedding-3-small", settings=template, api_key="key-two")

    assert first._settings is not second._settings
    assert first._settings["api_key"] == "key-one"
    assert second._settings["api_key"] == "key-two"
    assert template == {"dimensions": 512}


@pytest.mark.unit
def test_ollama_embedding_model_reads_api_headers_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_API_HEADERS", "X-Proxy-Token=abc,X-Other=1")

    model = OllamaEmbeddingModel("nomic-embed-text")

    assert model._settings["extra_headers"] == {"X-Proxy-Token": "abc", "X-Other": "1"}


@pytest.mark.unit
def test_ollama_embedding_model_merges_explicit_headers_over_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_API_HEADERS", "X-Proxy-Token=abc")

    model = OllamaEmbeddingModel("nomic-embed-text", settings={"extra_headers": {"X-Proxy-Token": "explicit"}})

    assert model._settings["extra_headers"]["X-Proxy-Token"] == "explicit"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"OLLAMA_BASE_URL": "http://remote:12345"}, "http://remote:12345/v1"),
        ({"OLLAMA_BASE_URL": "http://remote:12345/api"}, "http://remote:12345/v1"),
        ({"OLLAMA_BASE_URL": "http://remote:12345", "OLLAMA_API_BASE": "http://api-base:1"}, "http://api-base:1/v1"),
    ],
)
def test_ollama_models_read_base_url_from_env(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], expected: str
) -> None:
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    assert OllamaChatModel("llama3.1")._settings["base_url"] == expected
    assert OllamaEmbeddingModel("nomic-embed-text")._settings["api_base"] == expected
