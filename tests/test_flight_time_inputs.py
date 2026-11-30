"""Exercise historical prediction input validation and lookup parameter binding."""
from datetime import date, time
import pytest
from _flightops_support import base_reference


@pytest.mark.parametrize("day", [date(2025, 10, 31), date(2026, 1, 1)])
def test_dates_outside_held_out_period_are_rejected(predictor, day):
    with pytest.raises(predictor["PredictionUnavailable"]):
        predictor["model_features"](day, "AA", "JFK", "LAX", time(10), time(13))


def test_overnight_local_clock_inputs_are_preserved(predictor):
    calls = []
    def query(sql, params):
        calls.append((sql, params))
        return [base_reference()]
    predictor["run_sql"] = query
    frame = predictor["model_features"](date(2025, 11, 5), "AA", "JFK", "LAX", time(23, 30), time(1, 15))
    assert frame.iloc[0]["departure_hour"] == 23 and frame.iloc[0]["arrival_hour"] == 1
    assert calls[0][1] == ("2025-11-05", "AA", "JFK", "LAX")
    assert "LIMIT 2" in calls[0][0]


def test_duplicate_lookup_rows_are_rejected(predictor):
    predictor["run_sql"] = lambda *args: [base_reference(), base_reference()]
    with pytest.raises(RuntimeError, match="duplicate"):
        predictor["model_features"](date(2025, 11, 5), "AA", "JFK", "LAX", time(10), time(13))


def test_missing_lookup_is_controlled(predictor):
    predictor["run_sql"] = lambda *args: []
    with pytest.raises(predictor["PredictionUnavailable"]):
        predictor["model_features"](date(2025, 11, 5), "AA", "JFK", "LAX", time(10), time(13))
