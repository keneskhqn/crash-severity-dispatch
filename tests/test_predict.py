"""The prediction function the API calls. Skipped until notebooks 10 and 11 have created the model files."""
import pytest

from src.models.predict import CALIBRATION_FILE, FATAL_META_FILE, META_FILE

pytestmark = pytest.mark.skipif(not (META_FILE.exists() and CALIBRATION_FILE.exists() and FATAL_META_FILE.exists()),
                                reason="run notebooks 10 and 11 first")

FACTS = {"road_type": 6, "speed_limit": 60, "first_road_class": 3, "urban_or_rural_area": 2,
         "junction_detail": 0, "hour": 2, "day_of_week": 7, "is_weekend": 1, "month": 11, "is_dark": 1,
         "weather_conditions": 1, "road_surface_conditions": 2, "police_force": 20,
         "collision_injury_based": 1, "n_vehicles": "1", "has_motorcycle": "yes"}


def test_output_fields():
    from src.models.predict import predict
    r = predict(FACTS)
    assert set(r) == {"p_ksi", "p_fatal", "priority", "critical", "red_flags", "escalated_by", "top3",
                      "model_version", "fatal_model_version"}
    assert 0 <= r["p_ksi"] <= 1 and 0 <= r["p_fatal"] <= 1
    assert r["p_fatal"] < r["p_ksi"]  # a death is also a KSI collision
    assert r["priority"] in {"High", "Medium", "Low"}
    assert isinstance(r["critical"], bool) and r["red_flags"] == []
    assert len(r["top3"]) == 3 and all(t["effect"] in "+-" for t in r["top3"])


def test_missing_caller_facts_become_unknown():
    from src.models.predict import predict
    facts = {k: v for k, v in FACTS.items() if k not in ("n_vehicles", "has_motorcycle")}
    assert 0 <= predict(facts)["p_ksi"] <= 1


def test_invalid_caller_value_is_rejected():
    from src.models.predict import predict
    with pytest.raises(ValueError):
        predict({**FACTS, "has_motorcycle": "maybe"})


def test_missing_road_feature_is_rejected():
    from src.models.predict import predict
    with pytest.raises(ValueError, match="speed_limit"):
        predict({k: v for k, v in FACTS.items() if k != "speed_limit"})


def test_motorcycle_raises_risk():
    from src.models.predict import predict
    assert predict(FACTS)["p_ksi"] > predict({**FACTS, "has_motorcycle": "no"})["p_ksi"]


def test_predict_call_needs_only_location_and_time():
    from src.models.predict import predict_call
    r = predict_call(53.4808, -2.2426, "2026-12-08T08:10")
    assert r["priority"] in {"High", "Medium", "Low"}
    assert r["road"]["speed_limit"] > 0 and r["road"]["lookup_distance_m"] >= 0
    assert r["features"]["has_motorcycle"] == "unknown"
    assert r["features"]["day_of_week"] == 3  # Tuesday


def test_predict_call_uses_caller_facts():
    from src.models.predict import predict_call
    call = dict(latitude=53.7956, longitude=-2.6806, time="2026-12-12T02:15")
    with_moto = predict_call(**call, caller_facts={"has_motorcycle": "yes"})
    without = predict_call(**call, caller_facts={"has_motorcycle": "no"})
    assert with_moto["p_ksi"] > without["p_ksi"]


CALLS = {
    "M6 near Preston, caller unsure": dict(latitude=53.7956, longitude=-2.6806, time="2026-12-12T02:15"),
    "central Manchester, two cars": dict(latitude=53.4808, longitude=-2.2426, time="2026-12-08T08:10",
                                         caller_facts={"n_vehicles": "2", "has_motorcycle": "no"}),
    "central Liverpool, pedestrian": dict(latitude=53.4084, longitude=-2.9916, time="2026-12-10T18:30",
                                          caller_facts={"pedestrian_involved": "yes"}),
}


def test_every_call_is_scored_on_the_crash_scale():
    """Merseyside (force 5) does not record with CRASH; its calls must still get collision_injury_based = 1."""
    from src.models.predict import predict_call
    r = predict_call(**CALLS["central Liverpool, pedestrian"])
    assert r["road"]["police_force"] == 5
    assert r["features"]["collision_injury_based"] == 1


@pytest.mark.parametrize("name", list(CALLS))
def test_police_fields_are_never_shown_as_reasons(name):
    from src.models.predict import NOT_A_REASON, predict_call
    top3 = predict_call(**CALLS[name])["top3"]
    assert len(top3) == 3
    assert not {t["feature"] for t in top3} & NOT_A_REASON


def test_predict_call_rejects_bad_input():
    from src.models.predict import predict_call
    with pytest.raises(ValueError, match="latitude"):
        predict_call(40.0, -2.2, "2026-12-08T08:10")
    with pytest.raises(ValueError, match="unknown caller facts"):
        predict_call(53.48, -2.24, "2026-12-08T08:10", caller_facts={"has_tractor": "yes"})


def test_motorcycle_raises_death_risk():
    from src.models.predict import predict
    assert predict(FACTS)["p_fatal"] > predict({**FACTS, "has_motorcycle": "no"})["p_fatal"]


def test_red_flag_makes_a_low_call_high_and_critical():
    from src.models.predict import predict_call
    call = CALLS["central Manchester, two cars"]
    plain = predict_call(**call)
    assert plain["priority"] != "High" and not plain["critical"]
    flagged = predict_call(**call, red_flags=["unconscious"])
    assert flagged["priority"] == "High" and flagged["critical"] and flagged["escalated_by"] == "red_flags"
    assert flagged["p_ksi"] == plain["p_ksi"] and flagged["p_fatal"] == plain["p_fatal"]


def test_unknown_red_flag_is_rejected():
    from src.models.predict import predict_call
    with pytest.raises(ValueError, match="unknown red flags"):
        predict_call(**CALLS["central Manchester, two cars"], red_flags=["screaming"])


def test_optional_facts_are_optional():
    from src.models.predict import predict_call
    from src.schema import OPTIONAL_FIELDS
    call = CALLS["central Manchester, two cars"]
    plain = predict_call(**call)
    unknown = {**call["caller_facts"], **{f: "unknown" for f in OPTIONAL_FIELDS}}
    assert predict_call(**{**call, "caller_facts": unknown}) == plain
    assert all(plain["features"][f] == "unknown" for f in OPTIONAL_FIELDS)


def test_optional_facts_change_the_risk():
    from src.models.predict import predict_call
    call = CALLS["M6 near Preston, caller unsure"]
    plain = predict_call(**call)
    worse = predict_call(**call, caller_facts={"n_casualties": "3+", "left_carriageway": "yes", "elderly_casualty": "yes"})
    assert worse["p_ksi"] > plain["p_ksi"] and worse["p_fatal"] > plain["p_fatal"]


def test_invalid_optional_fact_is_rejected():
    from src.models.predict import predict_call
    with pytest.raises(ValueError, match="n_casualties"):
        predict_call(**CALLS["M6 near Preston, caller unsure"], caller_facts={"n_casualties": "7"})


@pytest.mark.parametrize("name", list(CALLS))
def test_facts_nobody_mentioned_are_not_reasons(name):
    from src.models.predict import predict_call
    assert all(t["value"] != "unknown" for t in predict_call(**CALLS[name])["top3"])
