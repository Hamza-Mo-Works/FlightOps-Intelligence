"""Exercise deterministic ranking interpretation and full SQL-row presentation."""
from datetime import date, timedelta
import pytest


@pytest.mark.parametrize("question,metric,direction,count", [
    ("top five airports with highest taxi-out time", "M007", "DESC", 5),
    ("Which airport has the shortest taxi-out time?", "M007", "ASC", 1),
    ("top three carriers with best cancellation rate", "M009", "ASC", 3),
    ("top two carriers with worst on-time arrival rate", "M010", "ASC", 2),
    ("top ten carriers with most punctual performance", "M010", "DESC", 10),
])
def test_ranking_wording_overrides_model_suggestions(backend, question, metric, direction, count):
    assert backend["resolve_ranking_direction"](question, metric, "DESC") == direction
    assert backend["resolve_ranking_count"](question, 5) == count


def test_conflicting_direction_is_rejected(backend):
    with pytest.raises(backend["AnalysisRejected"]):
        backend["resolve_ranking_direction"]("highest and lowest taxi-out", "M007")


def trend_result():
    rows = [{"period_start": (date(2025, 1, 1) + timedelta(days=index)).isoformat(),
             "metrics": {"M001": {"value": index + 1, "unit": "flights", "observations": index + 1}}}
            for index in range(31)]
    return {"status": "success", "domain": "OPS", "intent": "trend", "grain": "day",
            "period": ["2025-01-01", "2025-01-31"], "metric_ids": ["M001"], "results": rows}


def test_display_keeps_every_sql_row(backend):
    result = trend_result()
    assert len(backend["prepare_sql_presentation"](result)["rows"]) == 31
    summary = backend["_model_tool_payload"](result)
    assert summary["result_count"] == 31
    assert summary["metric_summaries"]["M001"]["highest"] == {"date": "2025-01-31", "value": 31}


def test_missing_day_and_null_value_are_distinct(backend):
    result = trend_result()
    del result["results"][1]
    result["results"][1]["metrics"]["M001"]["value"] = None
    display = backend["prepare_sql_presentation"](result)
    assert display["missing_dates"] == ["2025-01-02"]
    assert display["null_value_dates"] == ["2025-01-03"]
    assert len(display["rows"]) == 30
