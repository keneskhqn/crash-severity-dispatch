"""Request bodies of the API. Allowed values come from src/schema.py, so /docs always matches the models."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from src.schema import ALL_CALLER_FIELDS, RED_FLAGS, UNKNOWN

RedFlag = Literal[tuple(RED_FLAGS)]

# One optional field per caller fact: n_vehicles: "1" | "2" | "3+" | "unknown", has_motorcycle: "yes" | ...
CallerFacts = create_model(
    "CallerFacts",
    __config__=ConfigDict(extra="forbid"),
    **{field: (Literal[tuple(values)], UNKNOWN) for field, values in ALL_CALLER_FIELDS.items()},
)


class Call(BaseModel):
    """What is known about a call without its text: where, when, and what the dispatcher ticked."""
    model_config = ConfigDict(extra="forbid")

    latitude: float = Field(description="Great Britain only: 49.0 to 61.5", examples=[53.7956])
    longitude: float = Field(description="Great Britain only: -9.0 to 2.5", examples=[-2.6806])
    time: str | None = Field(None, description="ISO time, UK local if no timezone. Default: now",
                             examples=["2026-12-12T02:15"])
    caller_facts: CallerFacts = Field(default_factory=CallerFacts)
    red_flags: list[RedFlag] = Field(default_factory=list, examples=[["trapped"]])


class TextCall(Call):
    """A call with its transcript. caller_facts and red_flags are optional corrections by the dispatcher."""
    transcript: str = Field(min_length=1, max_length=20_000,
                            examples=["A motorbike hit a car on the motorway, the rider isn't moving"])
