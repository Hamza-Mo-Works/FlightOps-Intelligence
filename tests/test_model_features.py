"""Validate prediction feature ordering and numerical dtypes from source builders."""
from datetime import date, time
from _flightops_support import base_reference, declarations, source_path


def test_v1_feature_order_and_numeric_dtypes(predictor):
    predictor["run_sql"] = lambda *args: [base_reference()]
    frame = predictor["model_features"](date(2025, 11, 5), "AA", "JFK", "LAX", time(10), time(13))
    assert list(frame.columns) == list(predictor["FEATURES"])
    assert len(frame.columns) == 18
    assert all(str(frame[column].dtype) == "float32" for column in predictor["NUMERICAL"])


def test_v2_release_and_predictor_feature_orders_match(weather):
    release = declarations(source_path("ML_V2/22_FlightOps_V2_Original_Release.py"))
    assert list(release["FEATURES"]) == list(weather["FEATURES"])
    assert len(weather["FEATURES"]) == len(set(weather["FEATURES"])) == 40
