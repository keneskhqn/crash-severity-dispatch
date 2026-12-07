"""Prediction interface shared with the API (Role 3).

For now this is a STUB: it validates the input and returns a fixed answer,
so the API can be built before the real model exists. The signature and the
output keys stay the same when the trained CatBoost model is plugged in.
"""
from src.schema import CALLER_FIELDS, UNKNOWN

MODEL_VERSION = "stub-0"

# p_ksi >= HIGH -> High, >= MEDIUM -> Medium, else Low (tuned later on validation data)
HIGH, MEDIUM = 0.5, 0.2


def priority_from_p(p_ksi: float) -> str:
    if p_ksi >= HIGH:
        return "High"
    if p_ksi >= MEDIUM:
        return "Medium"
    return "Low"


def validate_facts(facts: dict) -> dict:
    """Fill missing caller fields with 'unknown' and reject invalid values."""
    clean = dict(facts)
    for field, allowed in CALLER_FIELDS.items():
        value = str(clean.get(field, UNKNOWN))
        if value not in allowed:
            raise ValueError(f"{field}={value!r}, expected one of {allowed}")
        clean[field] = value
    return clean


def predict(facts: dict) -> dict:
    """facts: caller fields + road/time/condition fields -> prediction."""
    validate_facts(facts)
    p_ksi = 0.3
    return {
        "p_ksi": p_ksi,
        "priority": priority_from_p(p_ksi),
        "top3": [
            {"feature": "speed_limit", "effect": "+"},
            {"feature": "pedestrian_involved", "effect": "+"},
            {"feature": "light_conditions", "effect": "+"},
        ],
        "model_version": MODEL_VERSION,
    }
