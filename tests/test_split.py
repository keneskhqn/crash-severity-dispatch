"""The temporal split must never leak future years into training."""
import numpy as np
import pandas as pd

from src.config import TEST_YEARS, TRAIN_YEARS, VAL_YEARS
from src.features.split import get_xy, split_by_year
from src.models.evaluate import high_band, high_threshold_for_recall
from src.schema import AT_CALL_FEATURES, TARGET


def _toy() -> pd.DataFrame:
    years = TRAIN_YEARS + VAL_YEARS + TEST_YEARS
    df = pd.DataFrame({"collision_year": np.repeat(years, 3), TARGET: 0})
    for col in AT_CALL_FEATURES:
        df[col] = 1
    return df


def test_years_do_not_overlap():
    train, val, test = split_by_year(_toy())
    assert set(train["collision_year"]) == set(TRAIN_YEARS)
    assert set(val["collision_year"]) == set(VAL_YEARS)
    assert set(test["collision_year"]) == set(TEST_YEARS)


def test_split_keeps_every_row_once():
    df = _toy()
    assert sum(len(part) for part in split_by_year(df)) == len(df)


def test_x_has_only_at_call_features():
    X, y = get_xy(_toy())
    assert list(X.columns) == AT_CALL_FEATURES
    assert TARGET not in X.columns and len(y) == len(X)


def test_high_threshold_reaches_target_recall():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1000)
    p = rng.random(1000)
    t = high_threshold_for_recall(y, p, 0.85)
    assert high_band(y, p >= t)["recall_high"] >= 0.85


def test_hide_caller_facts_only_touches_caller_fields():
    from src.features.masking import hide_caller_facts
    from src.schema import CALLER_FIELDS, UNKNOWN

    X, _ = get_xy(pd.concat([_toy()] * 200, ignore_index=True))
    hidden = hide_caller_facts(X, rate=0.5, seed=0)
    for col in X.columns:
        if col in CALLER_FIELDS:
            assert 0.3 < (hidden[col] == UNKNOWN).mean() < 0.7
        else:
            assert hidden[col].equals(X[col])
