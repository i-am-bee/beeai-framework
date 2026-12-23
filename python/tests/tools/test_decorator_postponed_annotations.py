# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

# The annotations of the functions below are strings (PEP 563), as in any module that uses this import.
from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Literal

import pytest
from pydantic import BaseModel

from beeai_framework.tools import tool

if TYPE_CHECKING:
    from beeai_framework.context import RunContext


class Unit(StrEnum):
    CELSIUS = "celsius"
    FAHRENHEIT = "fahrenheit"


class Location(BaseModel):
    city: str


@tool
def get_forecast(city: str, unit: Literal["c", "f"] = "c", days: int | None = None) -> str:
    """Returns the forecast for the given city."""
    return f"{city} {unit} {days}"


@tool
def get_forecast_for_location(location: Location, unit: Unit = Unit.CELSIUS) -> str:
    """Returns the forecast for the given location."""
    assert isinstance(location, Location)
    return f"{location.city} {unit.value}"


@tool(with_context=True)
def get_unit(unit: Literal["c", "f"], context: RunContext) -> str:
    """Returns the unit; `RunContext` is imported for type checking only."""
    return unit


@pytest.mark.unit
def test_tool_schema_resolves_postponed_annotations() -> None:
    schema = get_forecast.input_schema.model_json_schema()

    assert schema["properties"]["unit"]["enum"] == ["c", "f"]
    assert schema["required"] == ["city"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_runs_with_postponed_annotations() -> None:
    result = await get_forecast.run({"city": "Paris", "unit": "f", "days": 2})
    assert result.get_text_content() == "Paris f 2"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_runs_with_postponed_model_and_enum_annotations() -> None:
    result = await get_forecast_for_location.run({"location": {"city": "Rome"}, "unit": "fahrenheit"})
    assert result.get_text_content() == "Rome fahrenheit"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_runs_with_type_checking_only_context_annotation() -> None:
    result = await get_unit.run({"unit": "f"})
    assert result.get_text_content() == "f"
