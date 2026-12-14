"""Time and darkness features computed from a call."""
from datetime import datetime

import pytest

from src.features.call_features import is_dark, parse_time, time_features

LONDON = (51.5074, -0.1278)


def test_stats19_day_of_week():
    # STATS19: 1 = Sunday ... 7 = Saturday
    assert time_features(parse_time("2026-12-13T10:00"))["day_of_week"] == 1  # Sunday
    assert time_features(parse_time("2026-12-14T10:00"))["day_of_week"] == 2  # Monday
    assert time_features(parse_time("2026-12-12T10:00"))["day_of_week"] == 7  # Saturday


def test_weekend_hour_month():
    f = time_features(parse_time("2026-12-12T23:40"))
    assert f == {"hour": 23, "day_of_week": 7, "is_weekend": 1, "month": 12}
    assert time_features(parse_time("2026-12-09T08:00"))["is_weekend"] == 0


def test_time_without_timezone_is_uk_local():
    assert parse_time("2026-07-01T12:00").utcoffset().total_seconds() == 3600  # British Summer Time
    assert parse_time(datetime.fromisoformat("2026-07-01T11:00+00:00")).hour == 12


@pytest.mark.parametrize("time, dark", [("2026-06-21T13:00", 0), ("2026-06-21T23:30", 1),
                                        ("2026-12-21T17:00", 1), ("2026-12-21T12:00", 0)])
def test_is_dark_in_london(time, dark):
    assert is_dark(*LONDON, parse_time(time)) == dark


def test_missing_weather_is_not_the_unknown_code():
    from src.features.call_features import _known_or
    assert _known_or(None, 1) == 1 and _known_or(9, 1) == 1 and _known_or(-1, 1) == 1
    assert _known_or(2, 1) == 2
