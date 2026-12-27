# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import pytest

from beeai_framework.adapters.watsonx_orchestrate._utils import beeai_message_to_watsonx_orchestrate_message
from beeai_framework.backend.message import AssistantMessage, MessageToolCallContent


@pytest.mark.unit
@pytest.mark.parametrize(
    ("raw_args", "expected_args"),
    [
        ('{"city": "Prague"}', {"city": "Prague"}),
        ("", {}),
        ("{invalid json", {}),
        ('{"city": "Prague"', {"city": "Prague"}),
        ("null", {}),
        ("[1, 2]", {}),
    ],
)
def test_beeai_message_to_watsonx_orchestrate_handles_malformed_tool_call_args(
    raw_args: str, expected_args: dict[str, str]
) -> None:
    message = AssistantMessage(
        MessageToolCallContent(id="call_1", tool_name="get_weather", args=raw_args),
    )

    result = beeai_message_to_watsonx_orchestrate_message(message)

    assert len(result) == 1
    assert result[0].tool_calls is not None
    assert len(result[0].tool_calls) == 1
    assert result[0].tool_calls[0].function.name == "get_weather"
    assert result[0].tool_calls[0].function.arguments == expected_args
