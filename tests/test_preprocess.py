"""Cleaning keeps unknown codes, drops only unusable rows and builds is_dark correctly."""
import pandas as pd

from src.features.preprocess import preprocess


def _toy() -> pd.DataFrame:
    return pd.DataFrame({
        "speed_limit":      [30, 30, -1, 60, 40, 30],
        "light_conditions": [1, 4, 1, 6, -1, 7],
        "weather_conditions": [9, 1, 1, 2, 1, -1],
    })


def test_drops_only_missing_speed_and_light():
    out = preprocess(_toy())
    assert len(out) == 4
    assert -1 not in set(out["speed_limit"])


def test_unknown_codes_are_kept():
    out = preprocess(_toy())
    assert {9, -1} <= set(out["weather_conditions"])


def test_is_dark():
    out = preprocess(_toy())
    assert out["is_dark"].tolist() == [0, 1, 1, 1]
