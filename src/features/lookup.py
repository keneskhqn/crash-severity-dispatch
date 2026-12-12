"""Road features from coordinates, using the nearest previous collisions.

At call time there is no police report, only the caller's location. The road around it is described by the
collisions recorded there before: we take the value of the NEAREST earlier collision whose value is known
(unknown/missing codes are skipped, up to K neighbours).

    from src.features.lookup import road_features
    road_features(53.48, -2.24)  # -> {"speed_limit": 30, "road_type": 6, ..., "police_force": 6}

Training uses the same procedure (`RoadLookup.lookup`) with two guards:
- a collision never finds itself (`exclude_ids`), otherwise it would copy its own police record;
- validation / test rows only search collisions from earlier years (the caller decides the reference years).
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from src.config import MODELS_DIR
from src.schema import ROAD_FIELDS

LOOKUP_FIELDS = ROAD_FIELDS + ["police_force"]
REFERENCE_FILE = MODELS_DIR / "road_lookup.parquet"
K = 5  # neighbours searched for a known value
EARTH_RADIUS_M = 6_371_000

# Codes that mean "unknown" / "missing" for each field: skipped when looking for a value.
UNKNOWN_CODES = {"road_type": {-1, 9}, "speed_limit": {-1}, "first_road_class": {-1},
                 "urban_or_rural_area": {-1, 3}, "junction_detail": {-1, 99}, "police_force": set()}


class RoadLookup:
    def __init__(self, reference: pd.DataFrame):
        """reference: past collisions with collision_index, latitude, longitude and LOOKUP_FIELDS."""
        ref = reference.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)
        self.ids = ref["collision_index"].to_numpy()
        self.values = {f: ref[f].to_numpy() for f in LOOKUP_FIELDS}
        self.tree = BallTree(np.radians(ref[["latitude", "longitude"]].to_numpy()), metric="haversine")

    def lookup(self, lat, lon, exclude_ids=None) -> pd.DataFrame:
        """Road features for many points at once. exclude_ids: each point's own collision_index, so a
        collision in the reference never finds itself."""
        coords = np.radians(np.column_stack([np.asarray(lat, float), np.asarray(lon, float)]))
        k = min(K + 1, len(self.ids))  # one extra in case the point finds itself
        dist, idx = self.tree.query(coords, k=k)
        usable = np.ones_like(idx, dtype=bool)
        if exclude_ids is not None:
            usable &= self.ids[idx] != np.asarray(exclude_ids)[:, None]
        elif k > K:
            usable[:, K] = False

        out = {}
        rows = np.arange(len(idx))
        first_usable = usable.argmax(axis=1)
        for f in LOOKUP_FIELDS:
            v = self.values[f][idx]
            known = usable & ~np.isin(v, list(UNKNOWN_CODES[f]))
            col = np.where(known.any(axis=1), known.argmax(axis=1), first_usable)
            out[f] = v[rows, col]
        out["lookup_distance_m"] = dist[rows, first_usable] * EARTH_RADIUS_M
        return pd.DataFrame(out)


@lru_cache(maxsize=1)
def _default_lookup() -> RoadLookup:
    if not REFERENCE_FILE.exists():
        raise FileNotFoundError(f"{REFERENCE_FILE} not found. Run notebooks/05_lookup.ipynb first.")
    return RoadLookup(pd.read_parquet(REFERENCE_FILE))


def road_features(lat: float, lon: float) -> dict:
    """For the API: road features at one location, from all collisions in models/road_lookup.parquet."""
    row = _default_lookup().lookup([lat], [lon]).iloc[0]
    return {f: int(row[f]) for f in LOOKUP_FIELDS} | {"lookup_distance_m": round(float(row["lookup_distance_m"]), 1)}
