"""Road lookup: nearest known value, never itself."""
import pandas as pd

from src.features.lookup import LOOKUP_FIELDS, RoadLookup


def _reference() -> pd.DataFrame:
    # three collisions on a line, ~111 m apart; the middle one has an unknown junction (-1)
    df = pd.DataFrame({"collision_index": ["a", "b", "c"],
                       "latitude": [51.000, 51.001, 51.002], "longitude": [0.0, 0.0, 0.0]})
    for f in LOOKUP_FIELDS:
        df[f] = [1, 2, 3]
    df["junction_detail"] = [0, -1, 13]
    return df


def test_nearest_value_is_used():
    out = RoadLookup(_reference()).lookup([51.0001], [0.0])
    assert out.loc[0, "speed_limit"] == 1
    assert out.loc[0, "lookup_distance_m"] < 20


def test_collision_never_finds_itself():
    ref = _reference()
    out = RoadLookup(ref).lookup(ref["latitude"], ref["longitude"], exclude_ids=ref["collision_index"])
    assert (out["speed_limit"].to_numpy() != ref["speed_limit"].to_numpy()).all()
    assert (out["lookup_distance_m"] > 100).all()


def test_unknown_codes_are_skipped():
    out = RoadLookup(_reference()).lookup([51.001], [0.0], exclude_ids=["b"])
    assert out.loc[0, "junction_detail"] in (0, 13)
    out = RoadLookup(_reference()).lookup([51.0011], [0.0])  # nearest is "b" with junction -1
    assert out.loc[0, "speed_limit"] == 2 and out.loc[0, "junction_detail"] != -1
