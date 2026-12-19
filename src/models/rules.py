"""Rules applied on top of the models. They can only raise a call's priority, never lower it.

- critical: the death-risk model puts the call among the riskiest calls -> priority at least High.
- red flags: the caller says someone is unconscious, not breathing, trapped, ... STATS19 has no
  fields about the state of the people hurt, so no model can learn these. Any red flag ->
  priority High and critical.
"""
from src.schema import RED_FLAGS


def validate_red_flags(red_flags) -> list[str]:
    flags = sorted(set(red_flags or []))
    unknown = [f for f in flags if f not in RED_FLAGS]
    if unknown:
        raise ValueError(f"unknown red flags: {unknown}, expected some of {RED_FLAGS}")
    return flags


def escalate(priority: str, critical: bool, red_flags=None) -> dict:
    """Final priority from the KSI band, the critical flag and the caller's red flags.
    escalated_by says what raised the priority above the KSI band (None if nothing did)."""
    flags = validate_red_flags(red_flags)
    escalated_by = None
    if flags:
        critical = True
        escalated_by = "red_flags"
    elif critical:
        escalated_by = "critical"
    if escalated_by and priority != "High":
        priority = "High"
    else:
        escalated_by = None
    return {"priority": priority, "critical": bool(critical), "red_flags": flags,
            "escalated_by": escalated_by}
