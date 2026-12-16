"""Prediction interface shared with the API (Role 3).

From a call (what the API should use):

    from src.models.predict import predict_call
    predict_call(latitude=53.48, longitude=-2.24, time="2026-12-13T02:15",
                 caller_facts={"has_motorcycle": "yes"}, weather_conditions=None)
    -> {"p_ksi": 0.41, "priority": "High", "top3": [...], "road": {...}, "model_version": "<MLflow run id>"}

From ready-made features (all 20 model features): `predict(features)`.

Uses the lookup-trained model (MODEL_NAME) and the files written by notebooks 03, 05 and 04:
models/<MODEL_NAME>.cbm / .json / _calibration.json, models/road_lookup.parquet
"""
import json
from functools import lru_cache

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from src.config import MODELS_DIR
from src.features.call_features import build_call_features
from src.features.lookup import LOOKUP_FIELDS
from src.schema import CALLER_FIELDS, SERVICE_FIELDS, UNKNOWN

MODEL_NAME = "catboost_lookup_v1"
NOT_A_REASON = set(SERVICE_FIELDS)
META_FILE = MODELS_DIR / f"{MODEL_NAME}.json"
CALIBRATION_FILE = MODELS_DIR / f"{MODEL_NAME}_calibration.json"


@lru_cache(maxsize=1)
def _load():
    """Load model, metadata and calibration once, on first use."""
    for f in (META_FILE, CALIBRATION_FILE):
        if not f.exists():
            raise FileNotFoundError(f"{f} not found. Run notebooks/03_catboost.ipynb, 05_lookup.ipynb and "
                                    f"04_calibration.ipynb first.")
    meta = json.loads(META_FILE.read_text())
    calibration = json.loads(CALIBRATION_FILE.read_text())
    model = CatBoostClassifier().load_model(MODELS_DIR / meta["model_file"])
    return model, meta, calibration


def validate_facts(facts: dict, features: list[str]) -> dict:
    """Caller facts may be missing (-> 'unknown'); every other feature is required and must be a whole
    number (STATS19 code, speed in mph, hour, ...)."""
    clean = {}
    for field, allowed in CALLER_FIELDS.items():
        value = str(facts.get(field, UNKNOWN))
        if value not in allowed:
            raise ValueError(f"{field}={value!r}, expected one of {allowed}")
        clean[field] = value
    missing = [f for f in features if f not in CALLER_FIELDS and f not in facts]
    if missing:
        raise ValueError(f"missing features: {missing}")
    for f in features:
        if f in CALLER_FIELDS:
            continue
        value = facts[f]
        if isinstance(value, bool) or float(value) != int(float(value)):
            raise ValueError(f"{f}={value!r}, expected a whole number")
        clean[f] = int(float(value))
    return clean


def calibrate(p_raw: np.ndarray, calibration: dict) -> np.ndarray:
    """Isotonic calibration = linear interpolation between the fitted points."""
    return np.interp(p_raw, calibration["x"], calibration["y"])


def priority_from_p(p_ksi: float, thresholds: dict) -> str:
    if p_ksi >= thresholds["high"]:
        return "High"
    if p_ksi >= thresholds["low"]:
        return "Medium"
    return "Low"


def predict(facts: dict) -> dict:
    """facts: caller facts + road/time/condition fields -> calibrated KSI probability, priority band and
    the three features that moved this prediction most (SHAP values, '+' raises the risk), leaving out
    NOT_A_REASON."""
    model, meta, calibration = _load()
    features = meta["features"]
    clean = validate_facts(facts, features)
    X = pd.DataFrame([clean])[features]

    p_raw = model.predict_proba(X)[:, 1]
    p_ksi = float(calibrate(p_raw, calibration)[0])

    shap = model.get_feature_importance(Pool(X, cat_features=meta["cat_features"]), type="ShapValues")[0, :-1]
    top = [i for i in np.argsort(-np.abs(shap)) if features[i] not in NOT_A_REASON][:3]
    top3 = [{"feature": features[i], "value": clean[features[i]],
             "effect": "+" if shap[i] > 0 else "-", "shap": round(float(shap[i]), 4)} for i in top]

    return {"p_ksi": round(p_ksi, 4),
            "priority": priority_from_p(p_ksi, calibration["thresholds"]),
            "top3": top3,
            "model_version": meta["mlflow_run_id"]}


def predict_call(latitude: float, longitude: float, time, caller_facts: dict | None = None,
                 weather_conditions: int | None = None, road_surface_conditions: int | None = None) -> dict:
    """Prediction from what an emergency call provides. Also returns the road found by the lookup, so the
    dispatcher can see what the model assumed about the location."""
    features = build_call_features(latitude, longitude, time, caller_facts,
                                   weather_conditions, road_surface_conditions)
    result = predict(features)
    result["road"] = {f: features[f] for f in LOOKUP_FIELDS + ["lookup_distance_m"]}
    result["features"] = {k: v for k, v in features.items() if k != "lookup_distance_m"}
    return result


def model_info() -> dict:
    """For the API's /model/info endpoint."""
    _, meta, calibration = _load()
    return {"model_version": meta["mlflow_run_id"], "model_file": meta["model_file"],
            "features": meta["features"], "caller_fields": {k: v for k, v in CALLER_FIELDS.items()},
            "thresholds": calibration["thresholds"], "val_metrics": meta["val_metrics"],
            "val_bands": calibration["val_bands"]}
