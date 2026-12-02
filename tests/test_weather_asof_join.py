"""Verify the inference weather snapshot cutoff and SQL session timezone gate."""
from datetime import datetime, timezone
import pytest


def test_snapshot_is_floored_and_bound_to_query(weather):
    calls = []
    def query(sql, params=()):
        calls.append((sql, params))
        return [{"timezone": "UTC"}] if "current_timezone" in sql else []
    weather["run_sql"] = query
    assert weather["_weather_at_cutoff"]("JFK", "LAX", datetime(2025, 11, 5, 14, 7, tzinfo=timezone.utc)) == {}
    assert calls[1][1] == ("JFK", "LAX", "2025-11-05 14:00:00")
    assert "station IN (?, ?)" in calls[1][0] and "slot_utc = CAST(? AS TIMESTAMP)" in calls[1][0]


def test_non_utc_warehouse_session_is_rejected(weather):
    weather["run_sql"] = lambda *args: [{"timezone": "America/New_York"}]
    with pytest.raises(RuntimeError, match="UTC"):
        weather["_require_sql_utc"]()


def test_duplicate_station_snapshot_is_rejected(weather):
    weather["_require_sql_utc"] = lambda: None
    weather["run_sql"] = lambda *args: [{"station": "JFK"}, {"station": "JFK"}]
    with pytest.raises(RuntimeError, match="Duplicate"):
        weather["_weather_at_cutoff"]("JFK", "LAX", datetime(2025, 11, 5, 14, tzinfo=timezone.utc))
