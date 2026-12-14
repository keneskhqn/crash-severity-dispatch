"""Build the model's features from what an emergency call provides: location, time and caller facts.

    build_call_features(53.48, -2.24, "2026-12-13T02:15", {"has_motorcycle": "yes"})

| Feature                        | Source                                                         |
|--------------------------------|----------------------------------------------------------------|
| road features + police_force   | nearest earlier collisions (src/features/lookup.py)            |
| hour, day_of_week, month, ...  | call time (UK local time)                                      |
| is_dark                        | sun below the horizon at that time and place (`astral`)        |
| collision_injury_based         | whether that police force records with CRASH (latest year)     |
| weather / road surface         | passed in by the API (e.g. from Open-Meteo), else fine / dry   |
| caller facts                   | passed in (from the call transcript); missing -> "unknown"     |

Why weather is never "unknown": in STATS19, unknown weather/surface (code 9 / -1) mostly comes from
self-reported minor collisions, so the model learned "unknown weather = low risk". A call without weather
data must not inherit that, so it gets the most common values instead (fine, dry: ~80% of collisions).
"""
import json
from datetime import datetime
from functools import lru_cache
from zoneinfo import ZoneInfo

from astral import Observer
from astral.sun import sun

from src.config import MODELS_DIR
from src.features.lookup import road_features
from src.schema import CALLER_FIELDS, UNKNOWN

UK_TIME = ZoneInfo("Europe/London")
FORCE_RECORDING_FILE = MODELS_DIR / "force_recording.json"
WEATHER_DEFAULT, SURFACE_DEFAULT = 1, 1  # "Fine no high winds", "Dry": most common
RECORDING_ARTEFACT_CODES = {-1, 9}  # unknown / missing: replaced by the default, see above
UK_BOUNDS = {"latitude": (49.0, 61.5), "longitude": (-9.0, 2.5)}


def parse_time(time) -> datetime:
    """ISO string or datetime. Without a timezone it is taken as UK local time, like STATS19."""
    t = datetime.fromisoformat(time) if isinstance(time, str) else time
    return t.replace(tzinfo=UK_TIME) if t.tzinfo is None else t.astimezone(UK_TIME)


def time_features(t: datetime) -> dict:
    day = (t.weekday() + 1) % 7 + 1  # STATS19: 1 = Sunday, 2 = Monday, ..., 7 = Saturday
    return {"hour": t.hour, "day_of_week": day, "is_weekend": int(day in (1, 7)), "month": t.month}


def is_dark(latitude: float, longitude: float, t: datetime) -> int:
    """1 if the sun is below the horizon (before sunrise or after sunset) at that place and time."""
    s = sun(Observer(latitude, longitude), date=t.date(), tzinfo=UK_TIME)
    return int(not (s["sunrise"] <= t < s["sunset"]))


def _known_or(code, default: int) -> int:
    return default if code is None or int(code) in RECORDING_ARTEFACT_CODES else int(code)


@lru_cache(maxsize=1)
def _force_recording() -> dict:
    if not FORCE_RECORDING_FILE.exists():
        raise FileNotFoundError(f"{FORCE_RECORDING_FILE} not found. Run notebooks/04_calibration.ipynb first.")
    return {int(k): v for k, v in json.loads(FORCE_RECORDING_FILE.read_text()).items()}


def build_call_features(latitude: float, longitude: float, time, caller_facts: dict | None = None,
                        weather_conditions: int | None = None, road_surface_conditions: int | None = None) -> dict:
    """All model features for one call, plus 'lookup_distance_m' (how far the nearest earlier collision is)."""
    for name, value in (("latitude", latitude), ("longitude", longitude)):
        low, high = UK_BOUNDS[name]
        if not low <= float(value) <= high:
            raise ValueError(f"{name}={value} is outside Great Britain ({low} to {high})")
    t = parse_time(time)
    road = road_features(latitude, longitude)
    caller_facts = caller_facts or {}
    unknown_fields = set(caller_facts) - set(CALLER_FIELDS)
    if unknown_fields:
        raise ValueError(f"unknown caller facts: {sorted(unknown_fields)}, expected {list(CALLER_FIELDS)}")

    return {
        **{f: caller_facts.get(f, UNKNOWN) for f in CALLER_FIELDS},
        **road,
        **time_features(t),
        "is_dark": is_dark(latitude, longitude, t),
        "weather_conditions": _known_or(weather_conditions, WEATHER_DEFAULT),
        "road_surface_conditions": _known_or(road_surface_conditions, SURFACE_DEFAULT),
        "collision_injury_based": _force_recording().get(road["police_force"], 1),
    }
