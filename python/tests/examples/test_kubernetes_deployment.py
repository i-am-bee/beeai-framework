# Copyright 2026 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import httpx
import pytest
from pydantic import ValidationError
from starlette.applications import Starlette

import beeai_framework.adapters.a2a.serve.server as a2a_server
from beeai_framework.serve.utils import LRUMemoryManager
from examples.deployment.kubernetes.agent_server import Settings, build_advertised_url, create_server
from tests.agents._scripted import ScriptedChatModel

pytestmark = pytest.mark.unit


class TestBuildAdvertisedUrl:
    def test_explicit_url_takes_precedence(self) -> None:
        url = build_advertised_url(
            {
                "A2A_AGENT_URL": "https://agent.example.com/a2a/",
                "K8S_SERVICE_NAME": "beeai-agent",
                "POD_NAMESPACE": "prod",
            },
            host="0.0.0.0",
            port=9999,
        )
        assert url == "https://agent.example.com/a2a"

    @pytest.mark.parametrize("bad_url", ["/", "beeai-agent.default.svc.cluster.local:9999", "http://:9999"])
    def test_rejects_invalid_http_agent_url(self, bad_url: str) -> None:
        with pytest.raises(ValueError, match="A2A_AGENT_URL"):
            build_advertised_url({"A2A_AGENT_URL": bad_url}, host="0.0.0.0", port=9999)

    def test_builds_cluster_dns_from_service_and_namespace(self) -> None:
        assert (
            build_advertised_url(
                {"K8S_SERVICE_NAME": "beeai-agent", "POD_NAMESPACE": "agents"}, host="0.0.0.0", port=9999
            )
            == "http://beeai-agent.agents.svc.cluster.local:9999"
        )
        assert (
            build_advertised_url({"K8S_SERVICE_NAME": "beeai-agent"}, host="0.0.0.0", port=8080, protocol="http_json")
            == "http://beeai-agent.default.svc.cluster.local:8080"
        )
        assert (
            build_advertised_url(
                {"K8S_SERVICE_NAME": "beeai-agent", "POD_NAMESPACE": "ai", "K8S_CLUSTER_DOMAIN": "corp.internal"},
                host="0.0.0.0",
                port=9999,
                protocol="grpc",
            )
            == "beeai-agent.ai.svc.corp.internal:9999"
        )

    @pytest.mark.parametrize("bind_host", ["0.0.0.0", "::", ""])
    def test_local_fallback_replaces_wildcard_host(self, bind_host: str) -> None:
        assert build_advertised_url({}, host=bind_host, port=9999) == "http://127.0.0.1:9999"

    def test_local_fallback_preserves_explicit_host(self) -> None:
        assert build_advertised_url({}, host="agent.local", port=9999) == "http://agent.local:9999"


class TestSettings:
    def test_reads_and_validates_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LLM_CHAT_MODEL", "ollama:granite4:micro")
        monkeypatch.setenv("A2A_PORT", "8080")
        monkeypatch.setenv("A2A_PROTOCOL", "http_json")
        monkeypatch.setenv("A2A_MEMORY_MAXSIZE", "250")
        monkeypatch.setenv("A2A_SEND_TRAJECTORY", "false")

        settings = Settings()
        assert settings.llm_chat_model == "ollama:granite4:micro"
        assert settings.a2a_port == 8080
        assert settings.a2a_protocol == "http_json"
        assert settings.a2a_memory_maxsize == 250
        assert settings.a2a_send_trajectory is False

    def test_rejects_invalid_values(self) -> None:
        with pytest.raises(ValidationError):
            Settings(a2a_port=0)
        with pytest.raises(ValidationError):
            Settings(a2a_memory_maxsize=0)


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["jsonrpc", "http_json"])
async def test_create_server_wires_health_agent_card_and_memory(
    protocol: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(a2a_host="0.0.0.0", a2a_port=9999, a2a_protocol=protocol, a2a_memory_maxsize=42)  # type: ignore[arg-type]
    server = create_server(
        settings,
        env={"K8S_SERVICE_NAME": "beeai-agent", "POD_NAMESPACE": "production"},
        llm=ScriptedChatModel([]),
    )

    assert isinstance(server._memory_manager, LRUMemoryManager)
    assert server._memory_manager._cache.maxsize == 42

    calls: list[tuple[Starlette, dict[str, Any]]] = []
    monkeypatch.setattr(a2a_server.uvicorn, "run", lambda app, **kwargs: calls.append((app, kwargs)))
    server.serve()

    app, run_kwargs = calls[0]
    assert run_kwargs == {"host": "0.0.0.0", "port": 9999}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        assert (await client.get("/health")).status_code == 503
        async with app.router.lifespan_context(app):
            health = await client.get("/health")
            card = (await client.get("/.well-known/agent-card.json")).json()
        assert (await client.get("/health")).status_code == 503

    assert health.status_code == 200
    assert health.text == "ok"
    assert card["name"] == "weather-agent"
    assert card["url"] == "http://beeai-agent.production.svc.cluster.local:9999"
    assert card["supportedInterfaces"]
    assert all(
        item["url"] == "http://beeai-agent.production.svc.cluster.local:9999" for item in card["supportedInterfaces"]
    )
