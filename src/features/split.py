"""Load the processed dataset, split it by year and build X / y for a model.

    from src.features.split import load_splits, get_xy
    train, val, test = load_splits()
    X_train, y_train = get_xy(train)
"""
import pandas as pd

from src.config import DATA_PROCESSED, TEST_YEARS, TRAIN_YEARS, VAL_YEARS
from src.features.preprocess import preprocess
from src.schema import AT_CALL_FEATURES, TARGET

DATASET = DATA_PROCESSED / "collisions.parquet"

NUMERIC_FEATURES = {"speed_limit", "hour", "month", "is_weekend", "is_dark",
                    "age_of_vehicle", "engine_capacity_cc"}


def load_dataset() -> pd.DataFrame:
    """The processed dataset after cleaning (src/features/preprocess.py)."""
    if not DATASET.exists():
        raise FileNotFoundError(f"{DATASET} not found. Run: python -m src.data.make_dataset")
    return preprocess(pd.read_parquet(DATASET))


def split_by_year(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Temporal split: train 2021-2023, validation 2024, test 2025 (years from src/config.py)."""
    year = df["collision_year"]
    return (df[year.isin(TRAIN_YEARS)].reset_index(drop=True),
            df[year.isin(VAL_YEARS)].reset_index(drop=True),
            df[year.isin(TEST_YEARS)].reset_index(drop=True))


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return split_by_year(load_dataset())


def categorical_features(features: list[str]) -> list[str]:
    return [f for f in features if f not in NUMERIC_FEATURES]


def get_xy(df: pd.DataFrame, features: list[str] = AT_CALL_FEATURES,
           target: str = TARGET) -> tuple[pd.DataFrame, pd.Series]:
    """X = only the given features (at-call by default), y = the target (KSI by default)."""
    return df[features].copy(), df[target].astype(int)
