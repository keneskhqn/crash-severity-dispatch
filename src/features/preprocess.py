"""Cleaning applied to the processed dataset before any model sees it.

Unknown / missing codes (-1, 9, 99) in categorical columns are deliberately KEPT as their own
category: they are not missing at random (mostly minor, self-reported collisions), so deleting
them would bias the KSI rate and imputing them would invent information.
"""
import pandas as pd

DAYLIGHT = 1
DARK = {4, 5, 6, 7}


def add_is_dark(df: pd.DataFrame) -> pd.DataFrame:
    """At call time we only know day vs dark (sun position from time + location, via `astral`),
    not whether street lights were on. So the model is trained on that same coarse signal."""
    df = df.copy()
    df["is_dark"] = df["light_conditions"].isin(DARK).astype(int)
    return df


def drop_unusable(df: pd.DataFrame) -> pd.DataFrame:
    """Rows whose value cannot be known or reconstructed (37 of 513,801)."""
    keep = (df["speed_limit"] != -1) & df["light_conditions"].isin(DARK | {DAYLIGHT})
    return df[keep].reset_index(drop=True)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    return add_is_dark(drop_unusable(df))
