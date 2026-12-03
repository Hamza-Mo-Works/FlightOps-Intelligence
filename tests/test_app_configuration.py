"""Check configuration failures and immutable V2 release manifest validation."""
import sys
import types
import pytest


def test_sql_warehouse_configuration_is_required(backend, monkeypatch):
    monkeypatch.delenv("FLIGHTOPS_WAREHOUSE_ID", raising=False)
    with pytest.raises(RuntimeError, match="WAREHOUSE_ID"):
        backend["run_sql"]("SELECT 1")


@pytest.fixture
def manifest_reader(weather, monkeypatch):
    manifest = {"source_training_run": weather["V2_ORIGINAL_RUN_ID"], "threshold": .2157,
        "feature_order": list(weather["FEATURES"]), "categorical_columns": list(weather["CATEGORICAL"]),
        "xgboost_version": "3.0.5", "category_levels": {name: ["known"] for name in weather["CATEGORICAL"]},
        "model_uri": "models:/contract-test"}
    class Classifier:
        def predict_proba(self, frame):
            raise AssertionError("Prediction is not part of manifest loading")
        def get_booster(self):
            return types.SimpleNamespace(feature_names=list(weather["FEATURES"]))
    mlflow = types.ModuleType("mlflow")
    mlflow.set_tracking_uri = lambda *args: None
    mlflow.artifacts = types.SimpleNamespace(load_dict=lambda uri: manifest)
    mlflow.xgboost = types.SimpleNamespace(load_model=lambda uri: Classifier())
    xgboost = types.ModuleType("xgboost")
    xgboost.__version__ = "3.0.5"
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)
    monkeypatch.setitem(sys.modules, "xgboost", xgboost)
    monkeypatch.setenv("FLIGHTOPS_V2_RELEASE_RUN_ID", "test-release")
    return manifest


def test_matching_release_manifest_is_accepted(weather, manifest_reader):
    _, manifest = weather["_load_v2_release"]()
    assert manifest is manifest_reader


@pytest.mark.parametrize("field,value", [("threshold", .5), ("source_training_run", "wrong-run"),
    ("feature_order", []), ("categorical_columns", []), ("xgboost_version", "different"), ("category_levels", {})])
def test_incompatible_release_is_rejected(weather, manifest_reader, field, value):
    manifest_reader[field] = value
    with pytest.raises(RuntimeError):
        weather["_load_v2_release"]()
