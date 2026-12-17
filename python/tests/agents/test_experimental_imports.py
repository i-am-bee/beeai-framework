# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import pytest


@pytest.mark.unit
@pytest.mark.filterwarnings("ignore:beeai_framework.agents.experimental:DeprecationWarning")
def test_experimental_rag_imports() -> None:
    from beeai_framework.agents.experimental.rag import RAGAgent
    from beeai_framework.agents.experimental.rag.agent import RAGAgent as Agent

    assert RAGAgent is Agent


@pytest.mark.unit
@pytest.mark.filterwarnings("ignore:beeai_framework.agents.experimental:DeprecationWarning")
def test_experimental_requirement_imports() -> None:
    from beeai_framework.agents import experimental, requirement
    from beeai_framework.agents.experimental import agent, types
    from beeai_framework.agents.requirement import agent as requirement_agent
    from beeai_framework.agents.requirement import types as requirement_types

    assert experimental.RequirementAgent is requirement.RequirementAgent
    assert experimental.RequirementAgentOutput is requirement.RequirementAgentOutput
    assert experimental.RequirementAgentRunState is requirement.RequirementAgentRunState
    assert agent is requirement_agent
    assert types is requirement_types
