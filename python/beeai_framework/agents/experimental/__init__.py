# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

import warnings

from beeai_framework.agents.requirement import RequirementAgent, RequirementAgentOutput, RequirementAgentRunState

warnings.warn(
    "beeai_framework.agents.experimental is deprecated and will be removed in a future release. "
    "Please use beeai_framework.agents.requirement instead.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["RequirementAgent", "RequirementAgentOutput", "RequirementAgentRunState"]
