import pytest

from src.audio.extract import extract_facts
from src.schema import CALLER_FIELDS, RED_FLAGS


def facts(text):
    return extract_facts(text)["caller_facts"]


def flags(text):
    return extract_facts(text)["red_flags"]


def test_example_from_brief():
    out = extract_facts("A motorbike hit a car on the motorway, the rider isn't moving")
    assert out["caller_facts"] == {"n_vehicles": "2", "has_motorcycle": "yes"}
    assert out["red_flags"] == ["not_moving"]
    assert out["evidence"]["has_motorcycle"] == "motorbike"


@pytest.mark.parametrize("text,field", [
    ("a moped hit a wall", "has_motorcycle"),
    ("a cyclist fell off", "has_bicycle"),
    ("a lorry overturned", "has_hgv"),
    ("a coach hit a barrier", "has_bus"),
    ("a pedestrian was hit", "pedestrian_involved"),
])
def test_each_field_yes(text, field):
    assert facts(text)[field] == "yes"


@pytest.mark.parametrize("text,expected", [
    ("a car hit a tree", "1"),
    ("two cars crashed", "2"),
    ("a car and a lorry crashed", "2"),
    ("three cars crashed", "3+"),
    ("three or more vehicles", "3+"),
])
def test_number_of_vehicles(text, expected):
    assert facts(text)["n_vehicles"] == expected


def test_van_and_car_are_not_special_vehicles():
    f = facts("a van hit a car")
    assert f == {"n_vehicles": "2"}


def test_unknown_is_left_out_not_no():
    f = facts("a car hit a tree")
    for field in ("has_motorcycle", "has_bicycle", "has_hgv", "has_bus", "pedestrian_involved"):
        assert field not in f


def test_no_only_when_caller_says_so():
    f = facts("just two cars, nobody else involved")
    assert f["has_motorcycle"] == "no" and f["has_bus"] == "no"


def test_nothing_useful_said():
    out = extract_facts("hello, please send help")
    assert out["caller_facts"] == {} and out["red_flags"] == []


@pytest.mark.parametrize("text", [
    "he is not bleeding",
    "nobody is trapped",
    "there is no fire",
    "he is not unconscious",
])
def test_negated_flags_do_not_fire(text):
    assert flags(text) == []


def test_negated_vehicle_is_not_yes():
    assert facts("a car hit a wall, no motorbike")["has_motorcycle"] != "yes"


@pytest.mark.parametrize("text,flag", [
    ("he isn't moving", "not_moving"),
    ("she is not breathing", "not_breathing"),
    ("he stopped breathing", "not_breathing"),
    ("she is unconscious", "unconscious"),
    ("he is bleeding badly", "bleeding"),
    ("the driver is trapped", "trapped"),
    ("the car is on fire", "fire"),
])
def test_each_red_flag(text, flag):
    assert flag in flags(text)


@pytest.mark.parametrize("text", ["he is moving now", "she's breathing", "he is conscious and breathing"])
def test_positive_phrases_do_not_trigger_negative_flags(text):
    assert "not_moving" not in flags(text) and "not_breathing" not in flags(text)


def test_two_flags_in_one_call():
    assert set(flags("he is bleeding and not moving")) == {"bleeding", "not_moving"}


def test_fire_brigade_is_not_a_fire_flag():
    assert "fire" not in flags("send the fire brigade, a car hit a wall")


@pytest.mark.parametrize("text", [
    "a motorbike hit a car, the rider isn't moving",
    "just two cars, nobody else involved",
    "three lorries and a bus, a woman is trapped and bleeding",
    "",
    "asdf qwer",
])
def test_all_output_values_are_allowed(text):
    out = extract_facts(text)
    for field, value in out["caller_facts"].items():
        assert field in CALLER_FIELDS and value in CALLER_FIELDS[field]
    assert all(f in RED_FLAGS for f in out["red_flags"])
