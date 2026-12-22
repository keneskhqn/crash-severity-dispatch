"""Prediction interface shared with the API (Role 3).

From a call (what the API should use):

    from src.models.predict import predict_call
    predict_call(latitude=53.48, longitude=-2.24, time="2026-12-13T02:15",
                 caller_facts={"has_motorcycle": "yes"}, red_flags=["trapped"])
    -> {"p_ksi": 0.41, "p_fatal": 0.03, "priority": "High", "critical": True, "red_flags": ["trapped"],
        "escalated_by": "red_flags", "top3": [...], "road": {...}, "model_version": "<MLflow run id>", ...}

From ready-made features (all 24 model features): `predict(features)`.

Two models on the same 24 features (v2: 20 at-call features + 4 optional caller facts):
- KSI model (MODEL_NAME): p_ksi -> priority band and the top-3 reasons. Files from notebooks 10 and 11:
  models/<MODEL_NAME>.cbm / .json / _calibration.json, models/road_lookup.parquet
- death-risk model (FATAL_MODEL_NAME): p_fatal -> critical flag. Files from notebooks 10 and 11:
  models/<FATAL_MODEL_NAME>.cbm / .json
A critical call or a red flag raises the priority to High, never lowers it (src/models/rules.py).
"""
import json
from functools import lru_cache

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from src.config import MODELS_DIR
from src.features.call_features import build_call_features
from src.features.lookup import LOOKUP_FIELDS
from src.models.rules import escalate
from src.schema import ALL_CALLER_FIELDS, RED_FLAGS, SERVICE_FIELDS, UNKNOWN

MODEL_NAME = "catboost_lookup_v2"
FATAL_MODEL_NAME = "catboost_fatal_v2"
NOT_A_REASON = set(SERVICE_FIELDS)
META_FILE = MODELS_DIR / f"{MODEL_NAME}.json"
CALIBRATION_FILE = MODELS_DIR / f"{MODEL_NAME}_calibration.json"
FATAL_META_FILE = MODELS_DIR / f"{FATAL_MODEL_NAME}.json"


@lru_cache(maxsize=1)
def _load():
    """Load model, metadata and calibration once, on first use."""
    for f in (META_FILE, CALIBRATION_FILE):
        if not f.exists():
            raise FileNotFoundError(f"{f} not found. Run notebooks/10_models_v2.ipynb and "
                                    f"11_v2_service.ipynb first.")
    meta = json.loads(META_FILE.read_text())
    calibration = json.loads(CALIBRATION_FILE.read_text())
    model = CatBoostClassifier().load_model(MODELS_DIR / meta["model_file"])
    return model, meta, calibration


@lru_cache(maxsize=1)
def _load_fatal():
    """Death-risk model and its metadata (critical threshold), once, on first use."""
    if not FATAL_META_FILE.exists():
        raise FileNotFoundError(f"{FATAL_META_FILE} not found. Run notebooks/10_models_v2.ipynb and 11_v2_service.ipynb first.")
    meta = json.loads(FATAL_META_FILE.read_text())
    model = CatBoostClassifier().load_model(MODELS_DIR / meta["model_file"])
    return model, meta


def validate_facts(facts: dict, features: list[str]) -> dict:
    """Caller facts may be missing (-> 'unknown'); every other feature is required and must be a whole
    number (STATS19 code, speed in mph, hour, ...)."""
    clean = {}
    for field, allowed in ALL_CALLER_FIELDS.items():
        value = str(facts.get(field, UNKNOWN))
        if value not in allowed:
            raise ValueError(f"{field}={value!r}, expected one of {allowed}")
        clean[field] = value
    missing = [f for f in features if f not in ALL_CALLER_FIELDS and f not in facts]
    if missing:
        raise ValueError(f"missing features: {missing}")
    for f in features:
        if f in ALL_CALLER_FIELDS:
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


def predict(facts: dict, red_flags=None) -> dict:
    """facts: caller facts + road/time/condition fields -> calibrated KSI probability, death probability,
    final priority (KSI band, raised to High by the critical flag or a red flag) and the three features
    that moved the KSI prediction most (SHAP values, '+' raises the risk), leaving out NOT_A_REASON and facts nobody mentioned."""
    model, meta, calibration = _load()
    fatal_model, fatal_meta = _load_fatal()
    features = meta["features"]
    clean = validate_facts(facts, features)
    X = pd.DataFrame([clean])[features]

    p_raw = model.predict_proba(X)[:, 1]
    p_ksi = float(calibrate(p_raw, calibration)[0])
    p_fatal = float(fatal_model.predict_proba(X[fatal_meta["features"]])[:, 1][0])
    critical = p_fatal >= fatal_meta["critical"]["threshold"]

    shap = model.get_feature_importance(Pool(X, cat_features=meta["cat_features"]), type="ShapValues")[0, :-1]
    top = [i for i in np.argsort(-np.abs(shap))
           if features[i] not in NOT_A_REASON and clean[features[i]] != UNKNOWN][:3]
    top3 = [{"feature": features[i], "value": clean[features[i]],
             "effect": "+" if shap[i] > 0 else "-", "shap": round(float(shap[i]), 4)} for i in top]

    return {"p_ksi": round(p_ksi, 4),
            "p_fatal": round(p_fatal, 4),
            **escalate(priority_from_p(p_ksi, calibration["thresholds"]), critical, red_flags),
            "top3": top3,
            "model_version": meta["mlflow_run_id"],
            "fatal_model_version": fatal_meta["mlflow_run_id"]}


def predict_call(latitude: float, longitude: float, time, caller_facts: dict | None = None,
                 weather_conditions: int | None = None, road_surface_conditions: int | None = None,
                 red_flags: list[str] | None = None) -> dict:
    """Prediction from what an emergency call provides. red_flags: what the caller said about the people
    hurt (names in src/schema.py RED_FLAGS). Also returns the road found by the lookup, so the
    dispatcher can see what the model assumed about the location."""
    features = build_call_features(latitude, longitude, time, caller_facts,
                                   weather_conditions, road_surface_conditions)
    result = predict(features, red_flags)
    result["road"] = {f: features[f] for f in LOOKUP_FIELDS + ["lookup_distance_m"]}
    result["features"] = {k: v for k, v in features.items() if k != "lookup_distance_m"}
    return result


def model_info() -> dict:
    """For the API's /model/info endpoint."""
    _, meta, calibration = _load()
    _, fatal_meta = _load_fatal()
    return {"model_version": meta["mlflow_run_id"], "model_file": meta["model_file"],
            "features": meta["features"], "caller_fields": {k: v for k, v in ALL_CALLER_FIELDS.items()},
            "red_flags": RED_FLAGS, "thresholds": calibration["thresholds"], "val_metrics": meta["val_metrics"],
            "val_bands": calibration["val_bands"],
            "fatal_model": {"model_version": fatal_meta["mlflow_run_id"], "model_file": fatal_meta["model_file"],
                            "critical": fatal_meta["critical"], "val_metrics": fatal_meta["val_metrics"]}}
