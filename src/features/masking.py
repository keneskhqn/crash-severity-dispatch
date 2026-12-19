"""Hide caller facts to mimic real calls, where the caller often does not know or say them.

Training on data with some facts replaced by "unknown" teaches the model to cope with
incomplete calls instead of relying on perfect police-recorded facts.
"""
import numpy as np
import pandas as pd

from src.schema import CALLER_FIELDS, UNKNOWN


def hide_caller_facts(X: pd.DataFrame, rate: float, seed: int, fields=CALLER_FIELDS) -> pd.DataFrame:
    """Independently replace each caller fact with 'unknown' with probability `rate`.
    `fields`: which columns count as caller facts (default: the six in src/schema.py)."""
    X = X.copy()
    rng = np.random.default_rng(seed)
    for col in fields:
        if col in X.columns:
            X[col] = X[col].astype(str)
            X.loc[rng.random(len(X)) < rate, col] = UNKNOWN
    return X
