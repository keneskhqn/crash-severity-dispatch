"""Escalate only: the critical flag and red flags can raise the priority, never lower it."""
import pytest

from src.models.rules import escalate


@pytest.mark.parametrize("priority", ["High", "Medium", "Low"])
def test_nothing_to_escalate_keeps_the_band(priority):
    r = escalate(priority, critical=False)
    assert r == {"priority": priority, "critical": False, "red_flags": [], "escalated_by": None}


@pytest.mark.parametrize("priority", ["Medium", "Low"])
def test_critical_raises_to_high(priority):
    r = escalate(priority, critical=True)
    assert r["priority"] == "High" and r["escalated_by"] == "critical"


@pytest.mark.parametrize("priority", ["Medium", "Low"])
def test_red_flag_raises_to_high_and_critical(priority):
    r = escalate(priority, critical=False, red_flags=["trapped"])
    assert r["priority"] == "High" and r["critical"] and r["escalated_by"] == "red_flags"


def test_high_stays_high_and_is_not_marked_escalated():
    r = escalate("High", critical=True, red_flags=["bleeding"])
    assert r["priority"] == "High" and r["critical"] and r["escalated_by"] is None


def test_red_flags_are_deduplicated_and_sorted():
    assert escalate("Low", False, ["trapped", "bleeding", "trapped"])["red_flags"] == ["bleeding", "trapped"]


def test_unknown_red_flag_is_rejected():
    with pytest.raises(ValueError, match="unknown red flags"):
        escalate("Low", False, ["sad"])
