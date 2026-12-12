# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import pytest

pytest.importorskip("acp", reason="Optional module [acp_zed] not installed.")

from acp.schema import ResourceContentBlock, TextContentBlock

from beeai_framework.adapters.acp_zed.serve._utils import acp_zed_prompt_to_framework_msgs


@pytest.mark.unit
def test_prompt_keeps_resource_links() -> None:
    [message] = acp_zed_prompt_to_framework_msgs(
        [
            TextContentBlock(type="text", text="Explain"),
            ResourceContentBlock(type="resource_link", name="main.py", uri="file:///project/main.py"),
        ]
    )

    assert message.text == "Explain\n[main.py](file:///project/main.py)"
