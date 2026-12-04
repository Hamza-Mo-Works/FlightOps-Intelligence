"""Validate domain-scoped analytical tools and ranking limits."""
import pytest
from _flightops_support import standard_plan


@pytest.mark.parametrize("domain", ["OPS", "AIRPORT", "CARRIER"])
def test_tool_schema_exposes_only_domain_metrics(backend, domain):
    schema = backend["build_tool_schema"](domain)[0]["function"]["parameters"]
    assert set(schema["properties"]["metric_ids"]["items"]["enum"]) == backend["ALLOWED_METRIC_IDS"][domain]
    assert schema["additionalProperties"] is False


@pytest.mark.parametrize("top_n", [0, 11, True, "5", 2.5])
def test_invalid_ranking_limits_are_rejected(backend, top_n):
    with pytest.raises(backend["AnalysisRejected"]):
        backend["validate_plan"](standard_plan("AIRPORT", "ranking", top_n=top_n), "AIRPORT")


def test_cross_domain_metric_is_rejected(backend):
    with pytest.raises(backend["AnalysisRejected"]):
        backend["validate_plan"](standard_plan(metrics=["M010"]), "OPS")


def test_ranking_sql_has_evidence_threshold_and_stable_order(backend):
    calls = []
    def execute(sql, params, bucket):
        calls.append(sql)
        return [{"origin_airport": "JFK", "m007": 15.0, "m007_observations": 120}]
    backend["_cached_aggregate"] = execute
    backend["execute_analysis"](standard_plan("AIRPORT", "ranking"), "AIRPORT", "Which airport has the shortest taxi-out time?")
    assert "HAVING SUM(taxi_out_observations) >= 100" in calls[0]
    assert "ORDER BY m007 ASC NULLS LAST, origin_airport ASC LIMIT 1" in calls[0]
