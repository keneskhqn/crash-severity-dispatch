"""The at-call model must never see columns that leak the outcome."""
from src.schema import AT_CALL_FEATURES, FULL_REPORT_FEATURES, LEAKAGE_COLUMNS, RED_FLAGS, TARGETS

FORBIDDEN_PARTS = ("severity", "casualties", "police_officer_attend", "sex_of", "age_of_driver")


def test_at_call_has_no_leakage_columns():
    assert not set(AT_CALL_FEATURES) & LEAKAGE_COLUMNS


def test_full_report_has_no_leakage_columns():
    assert not set(FULL_REPORT_FEATURES) & LEAKAGE_COLUMNS


def test_no_forbidden_name_parts():
    for col in FULL_REPORT_FEATURES:
        assert not any(part in col for part in FORBIDDEN_PARTS), col


def test_targets_not_features():
    assert not set(TARGETS) & set(FULL_REPORT_FEATURES)


def test_red_flags_not_features():
    assert not set(RED_FLAGS) & set(FULL_REPORT_FEATURES)
