"""The four optional facts of the v2 models."""
import pandas as pd

from src.features.extra_facts import EXTRA_FIELDS, extra_facts, imperfect_answers
from src.schema import FULL_REPORT_FEATURES, LEAKAGE_COLUMNS, UNKNOWN

VEHICLE = pd.DataFrame({"collision_index": ["a", "a", "b"], "vehicle_leaving_carriageway": [0, 3, -1]})
CASUALTY = pd.DataFrame({"collision_index": ["a", "b", "b", "b", "b"], "casualty_type": [9, 0, 1, 0, 0],
                         "age_of_casualty": [70, 20, -1, 69, 30]})


def test_facts_from_police_tables():
    f = extra_facts(VEHICLE, CASUALTY)
    assert f.loc["a"].to_dict() == {"n_casualties": "1", "left_carriageway": "yes", "hurt_in_car": "yes",
                                    "elderly_casualty": "yes"}
    assert f.loc["b"].to_dict() == {"n_casualties": "3+", "left_carriageway": "no", "hurt_in_car": "no",
                                    "elderly_casualty": "no"}


def test_imperfect_answers_limits():
    X = pd.concat([extra_facts(VEHICLE, CASUALTY)] * 500, ignore_index=True)
    assert (imperfect_answers(X, 0, 0, 1) == X).all().all()
    assert (imperfect_answers(X, 1, 0, 1) == UNKNOWN).all().all()
    assert (imperfect_answers(X, 0, 1, 1) != X).all().all()
    noisy = imperfect_answers(X, 0.5, 0.1, 1)
    assert all(set(noisy[f]) <= set(v) for f, v in EXTRA_FIELDS.items())
    assert 0.45 < (noisy == UNKNOWN).mean().mean() < 0.55


def test_no_leakage_and_not_in_v1():
    assert not set(EXTRA_FIELDS) & LEAKAGE_COLUMNS
    assert not set(EXTRA_FIELDS) & set(FULL_REPORT_FEATURES)
