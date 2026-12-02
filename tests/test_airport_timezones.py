"""Check origin-local departures, UTC cutoffs and daylight-saving ambiguity."""
from datetime import date, time, datetime, timezone
import pytest


def test_origin_local_time_becomes_one_hour_predeparture_utc(weather):
    weather["_origin_timezone"] = lambda airport: "America/New_York"
    assert weather["_flight_cutoff_utc"](date(2025, 11, 5), time(10), "JFK") == datetime(2025, 11, 5, 14, tzinfo=timezone.utc)


@pytest.mark.parametrize("day,clock", [(date(2025, 11, 2), time(1, 30)), (date(2025, 3, 9), time(2, 30))])
def test_dst_transition_clock_values_are_rejected(weather, day, clock):
    weather["_origin_timezone"] = lambda airport: "America/New_York"
    with pytest.raises(weather["PredictionUnavailable"], match="daylight"):
        weather["_flight_cutoff_utc"](day, clock, "JFK")


def test_timezone_lookup_requires_one_row(weather):
    weather["run_sql"] = lambda *args: []
    with pytest.raises(weather["PredictionUnavailable"]):
        weather["_origin_timezone"]("JFK")
