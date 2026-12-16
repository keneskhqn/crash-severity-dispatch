"""Facts an eyewitness can usually see and say on the phone, beyond who was involved.

They come from the police report (vehicle and casualty tables) but describe visible circumstances,
not injuries, so a caller could report them:

| Field                 | Caller says                                  | STATS19 source (any vehicle / casualty)   |
|-----------------------|----------------------------------------------|-------------------------------------------|
| vehicle_overturned    | "the car flipped over"                       | skidding_and_overturning in {2, 4, 5}     |
| hit_roadside_object   | "it hit a tree / pole / wall"                | hit_object_off_carriageway in 1..11       |
| left_carriageway      | "it went off the road"                       | vehicle_leaving_carriageway in 1..8       |
| child_casualty        | "a child is hurt"                            | casualty aged under 16                    |
| elderly_casualty      | "an elderly person is hurt"                  | casualty aged 70 or over                  |

Each is "yes" if any vehicle / casualty has it, otherwise "no". A missing police value also becomes "no":
missing values here come mostly from self-reported minor collisions (8% KSI), so keeping them as
"unknown" would teach the model "unknown = minor" — and in a real call "unknown" just means the caller did
not say. Real "unknown" values are created only by hiding facts at random during training.
Used in Experiment 1 to test whether such facts would make the model more accurate.
"""
import pandas as pd

from src.config import DATA_RAW

RAW = "dft-road-casualty-statistics-{}-last-5-years.csv"
WITNESS_FIELDS = ["vehicle_overturned", "hit_roadside_object", "left_carriageway",
                  "child_casualty", "elderly_casualty"]


def _any(yes: pd.Series, ids: pd.Series) -> pd.Series:
    """'yes' if any row of the collision has it, else 'no'."""
    return yes.groupby(ids).any().map({True: "yes", False: "no"})


def witness_features() -> pd.DataFrame:
    """One row per collision_index with WITNESS_FIELDS ("yes" / "no" / "unknown")."""
    v = pd.read_csv(DATA_RAW / RAW.format("vehicle"), low_memory=False, dtype={"collision_index": str},
                    usecols=["collision_index", "skidding_and_overturning", "hit_object_off_carriageway",
                             "vehicle_leaving_carriageway"])
    c = pd.read_csv(DATA_RAW / RAW.format("casualty"), low_memory=False, dtype={"collision_index": str},
                    usecols=["collision_index", "age_of_casualty"])

    skid, off, leave, age = (v["skidding_and_overturning"], v["hit_object_off_carriageway"],
                             v["vehicle_leaving_carriageway"], c["age_of_casualty"])
    return pd.DataFrame({
        "vehicle_overturned": _any(skid.isin([2, 4, 5]), v["collision_index"]),
        "hit_roadside_object": _any(off.between(1, 11), v["collision_index"]),
        "left_carriageway": _any(leave.between(1, 8), v["collision_index"]),
        "child_casualty": _any(age.between(0, 15), c["collision_index"]),
        "elderly_casualty": _any(age >= 70, c["collision_index"]),
    })


def add_witness_features(df: pd.DataFrame) -> pd.DataFrame:
    return df.join(witness_features(), on="collision_index").fillna({f: "no" for f in WITNESS_FIELDS})
