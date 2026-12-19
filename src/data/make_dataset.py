"""Build one row per collision from the three STATS19 tables.

Run from the repo root:  python -m src.data.make_dataset
Output: data/processed/collisions.parquet
"""
import pandas as pd

from src.config import ALL_YEARS, DATA_PROCESSED, DATA_RAW
from src.schema import (CONDITION_FIELDS, FATAL_TARGET, FULL_REPORT_EXTRA, ROAD_FIELDS,
                        SERVICE_FIELDS, TARGET, TARGETS)

RAW = "dft-road-casualty-statistics-{}-last-5-years.csv"

MOTORCYCLE = {2, 3, 4, 5, 23, 97, 103, 104, 105, 106}
BICYCLE = {1}
HGV = {20, 21, 98, 113}
BUS = {10, 11, 110}
PEDESTRIAN_CLASS = 3

RAW_CONDITIONS = ["light_conditions"] + [c for c in CONDITION_FIELDS if c != "is_dark"]

VEHICLE_NUMERIC = ["age_of_vehicle", "engine_capacity_cc"]
VEHICLE_CATEGORICAL = [c for c in FULL_REPORT_EXTRA if c not in VEHICLE_NUMERIC]


def _yes_no(flag: pd.Series) -> pd.Series:
    return flag.map({True: "yes", False: "no"})


def load_collisions() -> pd.DataFrame:
    df = pd.read_csv(DATA_RAW / RAW.format("collision"), low_memory=False, dtype={"collision_index": str})
    df = df[df["collision_year"].isin(ALL_YEARS)].copy()

    df[TARGET] = df["collision_severity"].isin([1, 2]).astype(int)
    df[FATAL_TARGET] = (df["collision_severity"] == 1).astype(int)

    date = pd.to_datetime(df["date"], format="%d/%m/%Y")
    df["month"] = date.dt.month
    df["hour"] = pd.to_datetime(df["time"], format="%H:%M", errors="coerce").dt.hour
    df["is_weekend"] = df["day_of_week"].isin([1, 7]).astype(int)  # 1 = Sunday, 7 = Saturday

    nv = df["number_of_vehicles"]
    df["n_vehicles"] = nv.clip(upper=3).astype(str).replace({"3": "3+"})

    keep = (["collision_index", "collision_year", "date", "latitude", "longitude",
             "n_vehicles", "hour", "day_of_week", "is_weekend", "month"]
            + ROAD_FIELDS + RAW_CONDITIONS + SERVICE_FIELDS + TARGETS)
    return df[keep]


def vehicle_features() -> pd.DataFrame:
    v = pd.read_csv(DATA_RAW / RAW.format("vehicle"), low_memory=False, dtype={"collision_index": str},
                    usecols=["collision_index", "vehicle_reference", "vehicle_type"]
                    + FULL_REPORT_EXTRA)
    g = v.groupby("collision_index")
    out = pd.DataFrame({
        "has_motorcycle": g["vehicle_type"].agg(lambda s: s.isin(MOTORCYCLE).any()),
        "has_bicycle": g["vehicle_type"].agg(lambda s: s.isin(BICYCLE).any()),
        "has_hgv": g["vehicle_type"].agg(lambda s: s.isin(HGV).any()),
        "has_bus": g["vehicle_type"].agg(lambda s: s.isin(BUS).any()),
    })
    for col in out:
        out[col] = _yes_no(out[col])

    first = v.sort_values("vehicle_reference").drop_duplicates("collision_index")
    out = out.join(first.set_index("collision_index")[VEHICLE_CATEGORICAL])
    nums = v[["collision_index"] + VEHICLE_NUMERIC].copy()
    nums[VEHICLE_NUMERIC] = nums[VEHICLE_NUMERIC].where(nums[VEHICLE_NUMERIC] >= 0)
    out = out.join(nums.groupby("collision_index").max())
    return out


def casualty_features() -> pd.DataFrame:
    c = pd.read_csv(DATA_RAW / RAW.format("casualty"), low_memory=False, dtype={"collision_index": str},
                    usecols=["collision_index", "casualty_class"])
    ped = c.groupby("collision_index")["casualty_class"].agg(lambda s: (s == PEDESTRIAN_CLASS).any())
    return _yes_no(ped).rename("pedestrian_involved").to_frame()


def build() -> pd.DataFrame:
    df = load_collisions()
    df = df.join(vehicle_features(), on="collision_index")
    df = df.join(casualty_features(), on="collision_index")
    df["pedestrian_involved"] = df["pedestrian_involved"].fillna("no")
    return df.reset_index(drop=True)


def main() -> None:
    df = build()
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    path = DATA_PROCESSED / "collisions.parquet"
    df.to_parquet(path, index=False)
    print(f"{len(df):,} collisions -> {path}")
    print(f"KSI share: {df[TARGET].mean():.3f}, fatal share: {df[FATAL_TARGET].mean():.4f}")
    print(df.groupby("collision_year")[TARGETS].agg(["size", "mean"]).round(4))


if __name__ == "__main__":
    main()
