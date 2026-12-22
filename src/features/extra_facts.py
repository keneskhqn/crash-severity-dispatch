"""Four optional facts a caller with time to talk can add (models v2, notebook 10).

| Field             | Caller says                    | STATS19 source                               |
|-------------------|--------------------------------|----------------------------------------------|
| n_casualties      | "two people are hurt"          | number of casualty rows                      |
| left_carriageway  | "it went off the road"         | vehicle_leaving_carriageway in 1..8          |
| hurt_in_car       | "the driver is hurt"           | a casualty in a car or taxi (type 8, 9)      |
| elderly_casualty  | "an elderly person is hurt"    | a casualty aged 70 or over                   |

None of them has to be asked: a fact the caller does not mention is "unknown". The police record is complete,
a caller is not, so the models are trained on answers made imperfect by `imperfect_answers`.
"""
import numpy as np
import pandas as pd

from src.config import DATA_RAW
from src.schema import OPTIONAL_FIELDS, UNKNOWN

RAW = "dft-road-casualty-statistics-{}-last-5-years.csv"
EXTRA_FIELDS = OPTIONAL_FIELDS
CAR_OCCUPANT = {8, 9}
ELDERLY_AGE = 70


def extra_facts(vehicle: pd.DataFrame, casualty: pd.DataFrame) -> pd.DataFrame:
    """One row per collision_index with EXTRA_FIELDS, from the vehicle and casualty tables. A missing police
    value counts as "no", as in witness.py: missing values mostly mean a self-reported minor collision."""
    def any_of(flag, ids):
        return flag.groupby(ids).any().map({True: "yes", False: "no"})

    ids = casualty["collision_index"]
    n = casualty.groupby("collision_index").size()
    out = pd.DataFrame({
        "n_casualties": n.clip(upper=3).astype(str).replace({"3": "3+"}),
        "hurt_in_car": any_of(casualty["casualty_type"].isin(CAR_OCCUPANT), ids),
        "elderly_casualty": any_of(casualty["age_of_casualty"] >= ELDERLY_AGE, ids),
    })
    out["left_carriageway"] = any_of(vehicle["vehicle_leaving_carriageway"].between(1, 8),
                                     vehicle["collision_index"]).reindex(out.index).fillna("no")
    return out[list(EXTRA_FIELDS)]


def add_extra_facts(df: pd.DataFrame) -> pd.DataFrame:
    def read(table, cols):
        return pd.read_csv(DATA_RAW / RAW.format(table), usecols=["collision_index"] + cols,
                           dtype={"collision_index": str}, low_memory=False)
    facts = extra_facts(read("vehicle", ["vehicle_leaving_carriageway"]),
                        read("casualty", ["casualty_type", "age_of_casualty"]))
    out = df.join(facts, on="collision_index")
    if out[list(EXTRA_FIELDS)].isna().any().any():
        raise ValueError("some collisions have no casualty rows")
    return out


def imperfect_answers(X: pd.DataFrame, unknown, wrong: float, seed: int) -> pd.DataFrame:
    """Mimic callers: each extra fact is wrong with probability `wrong`, then "unknown" with probability
    `unknown` (one number, or one per row)."""
    X = X.copy()
    rng = np.random.default_rng(seed)
    for field, values in EXTRA_FIELDS.items():
        known = [v for v in values if v != UNKNOWN]
        code = pd.Categorical(X[field], categories=known).codes.astype(int)
        shift = rng.integers(1, len(known), len(X)) * (rng.random(len(X)) < wrong)
        answer = np.array(known, dtype=object)[(code + shift) % len(known)]
        answer[rng.random(len(X)) < np.asarray(unknown)] = UNKNOWN
        X[field] = answer
    return X
