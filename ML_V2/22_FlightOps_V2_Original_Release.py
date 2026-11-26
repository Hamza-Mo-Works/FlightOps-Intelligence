# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "xgboost",
# ]
# ///
# MAGIC %md
# MAGIC # Phase 15 — Prepare ORIGINAL Weather V2 for App
# MAGIC No training or model changes. This creates a tiny **separate release manifest**
# MAGIC pointing to the already-trained V2 Original XGBoost model, recording the
# MAGIC exact Jan–Aug training categories and the selected 0.2157 threshold.
# MAGIC The experimental 1,200-round model is NOT used. V1 remains unchanged.

# COMMAND ----------

# MAGIC %pip install xgboost

# COMMAND ----------

# MAGIC %restart_python

# COMMAND ----------

import mlflow
import xgboost as xgb
from pyspark.sql import functions as F

SOURCE_RUN_ID = "e93ad3a33e0648d7be81065fdf55659f"
FEATURE_TABLE = "flightops_intelligence.ml.flight_delay_features_v2_weather"
MODEL_NAME = "xgboost_v2_weather"  # model name logged by V2 Original training

CATEGORICAL = ["airline", "origin_airport", "destination_airport", "route"]
BASE_NUMERICAL = [
    "month", "day_of_week", "is_weekend", "departure_hour",
    "departure_minute", "arrival_hour", "arrival_minute", "distance_miles",
    "airline_prior_flights", "airline_prior_delay_rate",
    "airport_prior_flights", "airport_prior_delay_rate",
    "route_prior_flights", "route_prior_delay_rate",
]
WX_FIELDS = [
    "tmpf", "dwpf", "sknt", "gust", "vsby", "p01i", "skyl1",
    "adverse_reported", "overcast_reported", "available", "age_minutes",
]
WX_NUMERICAL = [f"{p}_wx_{f}" for p in ["origin", "dest"] for f in WX_FIELDS]
FEATURES = CATEGORICAL + BASE_NUMERICAL + WX_NUMERICAL
assert len(FEATURES) == 40

mlflow.set_tracking_uri("databricks")
source_run = mlflow.get_run(SOURCE_RUN_ID)
experiment_id = source_run.info.experiment_id

# MLflow 3 logs models separately from run artifacts. Find exactly the ORIGINAL
# run's native XGBoost model. Never guess or select the refined/boosted model.
models = mlflow.search_logged_models(
    experiment_ids=[experiment_id],
    filter_string=f"name = '{MODEL_NAME}'",
    output_format="list",
)
candidates = [m for m in models if m.source_run_id == SOURCE_RUN_ID]
assert len(candidates) == 1, (
    f"Expected one {MODEL_NAME} from original run {SOURCE_RUN_ID}, "
    f"found {len(candidates)}. Inspect the original MLflow run's Logged Model tab."
)
model_uri = f"models:/{candidates[0].model_id}"
original_model = mlflow.xgboost.load_model(model_uri)
assert hasattr(original_model, "predict_proba")
assert original_model.get_booster().feature_names == FEATURES

# XGBoost 3.0.x does NOT auto-recode pandas categories at inference. Recreate
# the categories learned from Jan–Aug only, matching pandas astype('category').
training = spark.table(FEATURE_TABLE).filter(F.col("flight_date") < "2025-09-01")
levels = {}
for col in CATEGORICAL:
    codes = [r[col] for r in training.select(col).distinct().collect() if r[col] is not None]
    levels[col] = sorted(str(c) for c in codes)
    assert levels[col], f"No training categories for {col}"

manifest = {
    "release_name": "FlightOps_Weather_V2_Original",
    "source_training_run": SOURCE_RUN_ID,
    "model_uri": model_uri,
    "model_name": MODEL_NAME,
    "xgboost_version": xgb.__version__,
    "threshold": 0.2157,
    "feature_order": FEATURES,
    "categorical_columns": CATEGORICAL,
    "category_levels": levels,
    "prediction_horizon_minutes": 60,
    "weather_reporting_latency_assumed_minutes": 15,
    "weather_lookup_table": "flightops_intelligence.silver.metar_weather_slots_15m_v2",
    "airport_reference_table": "flightops_intelligence.ml.airport_reference_v2",
    "status": "experimental_retrospective_weather_prediction",
}

mlflow.set_experiment(experiment_id=experiment_id)
with mlflow.start_run(run_name="FlightOps_V2_Original_App_Release") as release:
    mlflow.log_dict(manifest, "v2_release/manifest.json")
    mlflow.set_tags({
        "release": "V2_Original",
        "source_run_id": SOURCE_RUN_ID,
        "model_selection": "Original 350-tree V2; no boosted candidate",
    })
    release_id = release.info.run_id

# Verify manifest artifact and model identity. Nothing changes V1 or V2 models.
artifact_uri = f"runs:/{release_id}/v2_release/manifest.json"
assert mlflow.artifacts.load_dict(artifact_uri) == manifest
print("V2 ORIGINAL RELEASE READY")
print("FLIGHTOPS_V2_RELEASE_RUN_ID:", release_id)
print("Original V2 model URI:", model_uri)
print("Training categories:", {c: len(levels[c]) for c in CATEGORICAL})
print("Features:", len(FEATURES))
print("Threshold: 0.2157")
print("No models were trained or overwritten.")

# COMMAND ----------

