"""Baseline models, shared so every notebook compares against exactly the same baselines."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from src.config import SEED
from src.schema import CALLER_FIELDS


def rule(X: pd.DataFrame) -> pd.Series:
    """Dispatcher rule: High if motorcycle OR pedestrian OR speed limit >= 60 mph."""
    return ((X["has_motorcycle"] == "yes") | (X["pedestrian_involved"] == "yes")
            | (X["speed_limit"] >= 60)).astype(int)


def logistic_regression(features: list[str]) -> Pipeline:
    """Every feature one-hot encoded (rare values < 50 rows grouped)."""
    return make_pipeline(
        ColumnTransformer([("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50),
                            features)]),
        LogisticRegression(max_iter=2000, C=1.0),
    )


def random_forest() -> Pipeline:
    """Numeric codes kept as they are; only the text caller facts are turned into numbers."""
    caller = list(CALLER_FIELDS)
    return make_pipeline(
        ColumnTransformer([("caller", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                            caller)], remainder="passthrough"),
        RandomForestClassifier(n_estimators=300, min_samples_leaf=50, max_features="sqrt",
                               n_jobs=-1, random_state=SEED),
    )
