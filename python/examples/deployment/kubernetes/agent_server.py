import os
from collections.abc import Mapping
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field
from pydantic_settings import BaseSettings

from beeai_framework.adapters.a2a.serve.server import A2AServer, A2AServerConfig
from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.backend import ChatModel
from beeai_framework.memory import UnconstrainedMemory
from beeai_framework.serve.utils import LRUMemoryManager
from beeai_framework.tools.weather import OpenMeteoTool

ProtocolName = Literal["jsonrpc", "http_json", "grpc"]


class Settings(BaseSettings):
    llm_chat_model: str = "openai:gpt-4o-mini"
    a2a_host: str = "0.0.0.0"
    a2a_port: int = Field(default=9999, ge=1, le=65535)
    a2a_protocol: ProtocolName = "jsonrpc"
    a2a_memory_maxsize: int = Field(default=100, ge=1)
    a2a_send_trajectory: bool = True
    a2a_agent_name: str = "weather-agent"
    a2a_agent_description: str = "Weather assistant served over the A2A protocol."


def build_advertised_url(
    env: Mapping[str, str],
    *,
    host: str,
    port: int,
    protocol: ProtocolName = "jsonrpc",
) -> str:
    """Resolve the reachable URL advertised in the A2A AgentCard."""
    if raw_url := env.get("A2A_AGENT_URL", "").strip():
        url = raw_url.rstrip("/")
        if protocol != "grpc":
            parsed = urlparse(url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                raise ValueError(f"A2A_AGENT_URL must be an http(s) URL with a host, got {raw_url!r}.")
        return url

    if service_name := env.get("K8S_SERVICE_NAME", "").strip():
        namespace = env.get("POD_NAMESPACE", "").strip() or "default"
        cluster_domain = env.get("K8S_CLUSTER_DOMAIN", "").strip() or "cluster.local"
        authority = f"{service_name}.{namespace}.svc.{cluster_domain}:{port}"
    else:
        advertised_host = "127.0.0.1" if host in {"", "0.0.0.0", "::"} else host
        authority = f"{advertised_host}:{port}"

    return authority if protocol == "grpc" else f"http://{authority}"


def create_server(
    settings: Settings | None = None,
    *,
    env: Mapping[str, str] | None = None,
    llm: ChatModel | None = None,
) -> A2AServer:
    cfg = settings or Settings()
    advertised_url = build_advertised_url(
        os.environ if env is None else env,
        host=cfg.a2a_host,
        port=cfg.a2a_port,
        protocol=cfg.a2a_protocol,
    )
    agent = RequirementAgent(
        llm=llm if llm is not None else ChatModel.from_name(cfg.llm_chat_model),
        tools=[OpenMeteoTool()],
        memory=UnconstrainedMemory(),
        name=cfg.a2a_agent_name,
        description=cfg.a2a_agent_description,
    )
    return A2AServer(
        config=A2AServerConfig(host=cfg.a2a_host, port=cfg.a2a_port, protocol=cfg.a2a_protocol),
        memory_manager=LRUMemoryManager(maxsize=cfg.a2a_memory_maxsize),
    ).register(
        agent,
        name=cfg.a2a_agent_name,
        description=cfg.a2a_agent_description,
        url=advertised_url,
        send_trajectory=cfg.a2a_send_trajectory,
    )


def main() -> None:
    create_server().serve()


if __name__ == "__main__":
    main()
