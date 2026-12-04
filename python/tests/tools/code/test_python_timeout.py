# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

from typing import Any
from unittest.mock import patch

import httpx
import pytest

from beeai_framework.tools.code.python import PythonTool


@pytest.mark.unit
@pytest.mark.asyncio
async def test_code_interpreter_request_has_no_read_timeout() -> None:
    # The interpreter answers only after the code finishes, so the read must not time out
    # after httpx's default 5 seconds.
    clients: list[httpx.AsyncClient] = []
    real_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"stdout": "done\n", "stderr": "", "exit_code": 0, "files": {}})

    def make_client(**kwargs: Any) -> httpx.AsyncClient:
        client = real_client(transport=httpx.MockTransport(handler), **kwargs)
        clients.append(client)
        return client

    with patch("beeai_framework.tools.code.python.httpx.AsyncClient", side_effect=make_client):
        result = await PythonTool.call_code_interpreter(url="http://interpreter/v1/execute", body={})

    assert result["stdout"] == "done\n"
    assert len(clients) == 1
    assert clients[0].timeout.read is None
