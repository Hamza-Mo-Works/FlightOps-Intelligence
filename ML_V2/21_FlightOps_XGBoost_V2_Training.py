# Databricks notebook source
# MAGIC %md
# MAGIC # Phase 15.8 — XGBoost Weather-Enriched V2
# MAGIC
# MAGIC Train a separate XGBoost model using all Jan–Aug 2025 flights.
# MAGIC
# MAGIC Features: 18 existing BTS predictors + 22 weather predictors.
# MAGIC
# MAGIC Compare V2 against V1 on the same Sep–Oct validation dataset.
# MAGIC Preserve all V1 models, tables and application code.

# COMMAND ----------

# MAGIC %pip install xgboost

# COMMAND ----------

# MAGIC %restart_python

# COMMAND ----------

import gc
import pandas as pd
import xgboost as xgb
import mlflow

from pyspark.sql import functions as F

SOURCE = "flightops_intelligence.ml.flight_delay_features_v2_weather"

CATEGORICAL = [
    "airline",
    "origin_airport",
    "destination_airport",
    "route"
]

BASE_NUMERICAL = [
    "month", "day_of_week", "is_weekend",
    "departure_hour", "departure_minute",
    "arrival_hour", "arrival_minute",
    "distance_miles",
    "airline_prior_flights", "airline_prior_delay_rate",
    "airport_prior_flights", "airport_prior_delay_rate",
    "route_prior_flights", "route_prior_delay_rate"
]

WX_FIELDS = [
    "tmpf", "dwpf", "sknt", "gust",
    "vsby", "p01i", "skyl1",
    "adverse_reported", "overcast_reported",
    "available", "age_minutes"
]

WEATHER_NUMERICAL = [
    f"{prefix}_wx_{field}"
    for prefix in ["origin", "dest"]
    for field in WX_FIELDS
]

# Availability and age columns were created without the _wx_ infix
WEATHER_NUMERICAL = [
    c.replace("_wx_available", "_wx_available")
     .replace("_wx_age_minutes", "_wx_age_minutes")
    for c in WEATHER_NUMERICAL
]

NUMERICAL = BASE_NUMERICAL + WEATHER_NUMERICAL
FEATURES = CATEGORICAL + NUMERICAL

assert len(FEATURES) == 40

def load_features(start, end):
    return (
        spark.table(SOURCE)
        .filter(
            (F.col("flight_date") >= start) &
            (F.col("flight_date") < end)
        )
        .select(
            *[F.col(c).cast("string").alias(c) for c in CATEGORICAL],
            *[F.col(c).cast("float").alias(c) for c in NUMERICAL],
            F.col("delay_label").cast("int").alias("delay_label")
        )
        .toPandas()
    )

train_pd = load_features("2025-01-01", "2025-09-01")

assert len(train_pd) == 4592366

for col in CATEGORICAL:
    train_pd[col] = train_pd[col].astype("category")

category_levels = {
    col: train_pd[col].cat.categories
    for col in CATEGORICAL
}

X_train = train_pd[FEATURES]
y_train = train_pd["delay_label"].astype("int32")

print("Training records:", len(X_train))
print("Features:", len(FEATURES))
print("Weather predictors:", len(WEATHER_NUMERICAL))

v2_model = xgb.XGBClassifier(
    n_estimators=350,
    max_depth=5,
    learning_rate=0.05,
    min_child_weight=10,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=2.0,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    enable_categorical=True,
    max_cat_to_onehot=8,
    max_cat_threshold=64,
    random_state=42,
    n_jobs=4
)

with mlflow.start_run(
    run_name="FlightOps_XGBoost_V2_Weather_Full"
) as run:

    v2_model.fit(X_train, y_train)

    mlflow.log_params({
        "model_version": "V2_weather",
        "training_rows": len(X_train),
        "feature_count": len(FEATURES),
        "weather_feature_count": len(WEATHER_NUMERICAL),
        "training_period": "Jan-Aug 2025",
        "n_estimators": 350,
        "max_depth": 5,
        "learning_rate": 0.05
    })

    # New model artifact; V1 is not modified
    mlflow.xgboost.log_model(
        v2_model,
        name="xgboost_v2_weather"
    )

    v2_run_id = run.info.run_id

del train_pd, X_train, y_train
gc.collect()

print("V2 TRAINING COMPLETE")
print("MLflow Run ID:", v2_run_id)

# COMMAND ----------

import numpy as np

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve
)

val_pd = load_features("2025-09-01", "2025-11-01")

assert len(val_pd) == 1159898

for col in CATEGORICAL:
    val_pd[col] = pd.Categorical(
        val_pd[col],
        categories=category_levels[col]
    )

X_val = val_pd[FEATURES]
y_val = val_pd["delay_label"].astype("int32")

probabilities = v2_model.predict_proba(X_val)[:, 1]

roc_auc = roc_auc_score(y_val, probabilities)
pr_auc = average_precision_score(y_val, probabilities)

precision, recall, thresholds = precision_recall_curve(
    y_val, probabilities
)

f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / np.maximum(
        precision[:-1] + recall[:-1],
        1e-12
    )
)

best_idx = int(np.argmax(f1_scores))

best_threshold = float(thresholds[best_idx])
best_f1 = float(f1_scores[best_idx])
best_precision = float(precision[best_idx])
best_recall = float(recall[best_idx])

with mlflow.start_run(run_id=v2_run_id):
    mlflow.log_metrics({
        "validation_roc_auc": roc_auc,
        "validation_pr_auc": pr_auc,
        "validation_f1": best_f1,
        "validation_precision": best_precision,
        "validation_recall": best_recall,
        "validation_threshold": best_threshold
    })

print("=== XGBOOST V2 — WEATHER VALIDATION ===")
print(f"ROC-AUC:    {roc_auc:.4f}")
print(f"PR-AUC:     {pr_auc:.4f}")
print(f"Precision:  {best_precision:.4f}")
print(f"Recall:     {best_recall:.4f}")
print(f"F1:         {best_f1:.4f}")
print(f"Threshold:  {best_threshold:.4f}")

print("\n=== V1 VS V2 — SAME VALIDATION PERIOD ===")
print(f"ROC-AUC: V1=0.6720 | V2={roc_auc:.4f}")
print(f"PR-AUC:  V1=0.3008 | V2={pr_auc:.4f}")
print(f"F1:      V1=0.3830 | V2={best_f1:.4f}")

print("\nMLflow Run ID:", v2_run_id)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Phase 15.9 — V2 Final Evaluation
# MAGIC
# MAGIC Evaluate weather-enriched XGBoost on November–December 2025.
# MAGIC
# MAGIC Compare against V1 using the validation-selected threshold.
# MAGIC Do not retrain or modify the existing V1 model.

# COMMAND ----------

import gc
import mlflow
import pandas as pd
from pyspark.sql import functions as F
from sklearn.metrics import (
    accuracy_score, roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score,
    confusion_matrix, brier_score_loss
)

# Release validation data before loading the test set
for name in ["val_pd", "X_val", "y_val"]:
    if name in globals():
        del globals()[name]
gc.collect()

# Reuse V2 loading function
test_pd = load_features("2025-11-01", "2026-01-01")
assert len(test_pd) == 1127220

for col in CATEGORICAL:
    test_pd[col] = pd.Categorical(
        test_pd[col],
        categories=category_levels[col]
    )

X_test = test_pd[FEATURES]
y_test = test_pd["delay_label"].astype("int32")

# Existing trained V2 model — no retraining
probabilities = v2_model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= best_threshold).astype(int)

metrics = {
    "accuracy": accuracy_score(y_test, predictions),
    "roc_auc": roc_auc_score(y_test, probabilities),
    "pr_auc": average_precision_score(y_test, probabilities),
    "precision": precision_score(y_test, predictions, zero_division=0),
    "recall": recall_score(y_test, predictions, zero_division=0),
    "f1": f1_score(y_test, predictions, zero_division=0),
    "brier_score": brier_score_loss(y_test, probabilities)
}

tn, fp, fn, tp = confusion_matrix(
    y_test, predictions, labels=[0, 1]
).ravel()

print("=== XGBOOST V2 — TEST RESULTS ===")
print("Test flights:", len(y_test))
print("Threshold:", round(best_threshold, 4))

for metric, value in metrics.items():
    print(f"{metric}: {value:.4f}")

print(f"\nTP={tp:,} | FP={fp:,} | TN={tn:,} | FN={fn:,}")

print("\n=== V1 VS V2 — TEST PERIOD ===")
print(f"ROC-AUC: V1=0.6345 | V2={metrics['roc_auc']:.4f}")
print(f"PR-AUC:  V1=0.3341 | V2={metrics['pr_auc']:.4f}")
print(f"F1:      V1=0.4130 | V2={metrics['f1']:.4f}")

# Log to existing V2 run, not V1
with mlflow.start_run(run_id=v2_run_id):
    mlflow.log_metrics({
        f"test_{key}": value
        for key, value in metrics.items()
    })
    mlflow.log_param("test_period", "Nov-Dec 2025")

print("\nV2 evaluation saved to MLflow.")
print("Run ID:", v2_run_id)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Phase 15.10 — XGBoost V2 Refinement
# MAGIC
# MAGIC Run one controlled experiment using stronger boosting,
# MAGIC mild class weighting, and early stopping.
# MAGIC
# MAGIC Compare the refined model against V2 on the same validation flights.
# MAGIC Preserve the existing V1 and V2 model artifacts.

# COMMAND ----------

import gc
import pandas as pd
import xgboost as xgb
import mlflow

from pyspark.sql import functions as F

# Release previous test data from memory
for name in ["test_pd", "X_test", "y_test"]:
    globals().pop(name, None)

gc.collect()

# Full Jan-Aug training data
train_pd = load_features("2025-01-01", "2025-09-01")

# Small validation subset used ONLY for early stopping
stop_pd = (
    spark.table(SOURCE)
    .filter(
        (F.col("flight_date") >= "2025-09-01") &
        (F.col("flight_date") < "2025-11-01")
    )
    .sample(False, 0.15, seed=42)
    .select(
        *[F.col(c).cast("string").alias(c) for c in CATEGORICAL],
        *[F.col(c).cast("float").alias(c) for c in NUMERICAL],
        F.col("delay_label").cast("int")
    )
    .toPandas()
)

for c in CATEGORICAL:
    train_pd[c] = pd.Categorical(
        train_pd[c], categories=category_levels[c]
    )
    stop_pd[c] = pd.Categorical(
        stop_pd[c], categories=category_levels[c]
    )

X_train = train_pd[FEATURES]
y_train = train_pd["delay_label"].astype("int32")

X_stop = stop_pd[FEATURES]
y_stop = stop_pd["delay_label"].astype("int32")

refined_model = xgb.XGBClassifier(
    n_estimators=800,
    max_depth=6,
    learning_rate=0.04,
    min_child_weight=10,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_lambda=3.0,
    scale_pos_weight=1.3,
    objective="binary:logistic",
    eval_metric="aucpr",
    tree_method="hist",
    enable_categorical=True,
    max_cat_to_onehot=8,
    max_cat_threshold=64,
    early_stopping_rounds=40,
    random_state=42,
    n_jobs=4
)

with mlflow.start_run(
    run_name="FlightOps_XGBoost_V2_Weighted_Refinement"
) as run:

    refined_model.fit(
        X_train,
        y_train,
        eval_set=[(X_stop, y_stop)],
        verbose=False
    )

    mlflow.log_params({
        "model_version": "V2_refinement_candidate",
        "training_rows": len(X_train),
        "n_estimators": 800,
        "max_depth": 6,
        "learning_rate": 0.04,
        "scale_pos_weight": 1.3,
        "early_stopping_rounds": 40
    })

    mlflow.xgboost.log_model(
        refined_model,
        name="xgboost_v2_refined_candidate"
    )

    refined_run_id = run.info.run_id

print("REFINED MODEL TRAINED")
print("Best boosting iteration:", refined_model.best_iteration)
print("MLflow Run ID:", refined_run_id)

# Free memory before full validation
del train_pd, stop_pd, X_train, y_train, X_stop, y_stop
gc.collect()

# COMMAND ----------

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)

val_pd = load_features("2025-09-01", "2025-11-01")

for c in CATEGORICAL:
    val_pd[c] = pd.Categorical(
        val_pd[c], categories=category_levels[c]
    )

X_val = val_pd[FEATURES]
y_val = val_pd["delay_label"].astype("int32")

def evaluate_model(model, name):
    probabilities = model.predict_proba(X_val)[:, 1]

    # Validation-only threshold search
    candidates = []

    for threshold in np.arange(0.10, 0.601, 0.01):
        predicted = (probabilities >= threshold).astype(int)

        recall = recall_score(
            y_val, predicted, zero_division=0
        )

        if recall >= 0.60:
            candidates.append({
                "threshold": float(threshold),
                "accuracy": accuracy_score(y_val, predicted),
                "precision": precision_score(
                    y_val, predicted, zero_division=0
                ),
                "recall": recall,
                "f1": f1_score(
                    y_val, predicted, zero_division=0
                )
            })

    if not candidates:
        raise ValueError("No threshold met the 60% recall target")

    best = max(candidates, key=lambda x: x["accuracy"])

    best["model"] = name
    best["roc_auc"] = roc_auc_score(y_val, probabilities)
    best["pr_auc"] = average_precision_score(
        y_val, probabilities
    )

    return best

# Compare the original V2 against the NEW candidate
original = evaluate_model(v2_model, "V2 Original")
refined = evaluate_model(refined_model, "V2 Refined")

comparison = pd.DataFrame([original, refined])

print("=== VALIDATION COMPARISON ===")
display(comparison.round(4))

with mlflow.start_run(run_id=refined_run_id):
    mlflow.log_metrics({
        "validation_roc_auc": refined["roc_auc"],
        "validation_pr_auc": refined["pr_auc"],
        "validation_accuracy_at_60_recall": refined["accuracy"],
        "validation_precision_at_60_recall": refined["precision"],
        "validation_recall": refined["recall"],
        "validation_f1": refined["f1"],
        "validation_threshold": refined["threshold"]
    })

print("\nExisting V2 PR-AUC:", round(original["pr_auc"], 4))
print("Refined V2 PR-AUC:", round(refined["pr_auc"], 4))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Phase 15.11 — XGBoost Boosting Optimization
# MAGIC
# MAGIC **Objective:** Evaluate whether additional boosting rounds and a lower
# MAGIC learning rate improve weather-enriched arrival-delay prediction.
# MAGIC
# MAGIC **Experiment configuration**
# MAGIC - Original V2: 350 trees, learning rate 0.05
# MAGIC - New candidate: Maximum 1,200 trees, learning rate 0.025
# MAGIC - Tree depth: 5 (unchanged)
# MAGIC - Class weight: 1.0 (unchanged)
# MAGIC - Early stopping: 60 rounds
# MAGIC
# MAGIC **Evaluation strategy**
# MAGIC - Training: January–August 2025
# MAGIC - Early stopping: 15% of September–October
# MAGIC - Model comparison: Remaining 85% of September–October
# MAGIC - November–December: Excluded from tuning
# MAGIC
# MAGIC **Success criteria:** Higher PR-AUC and improved accuracy while
# MAGIC maintaining at least 60% delay recall.
# MAGIC
# MAGIC All existing V1 and V2 models remain unchanged.

# COMMAND ----------

import gc
import pandas as pd
import numpy as np
import xgboost as xgb
import mlflow

from pyspark.sql import functions as F

SOURCE = "flightops_intelligence.ml.flight_delay_features_v2_weather"

CATEGORICAL = [
    "airline", "origin_airport",
    "destination_airport", "route"
]

BASE_NUMERICAL = [
    "month", "day_of_week", "is_weekend",
    "departure_hour", "departure_minute",
    "arrival_hour", "arrival_minute",
    "distance_miles",
    "airline_prior_flights", "airline_prior_delay_rate",
    "airport_prior_flights", "airport_prior_delay_rate",
    "route_prior_flights", "route_prior_delay_rate"
]

WX_FIELDS = [
    "tmpf", "dwpf", "sknt", "gust",
    "vsby", "p01i", "skyl1",
    "adverse_reported", "overcast_reported",
    "available", "age_minutes"
]

WEATHER_NUMERICAL = [
    f"{p}_wx_{c}"
    for p in ["origin", "dest"]
    for c in WX_FIELDS
]

NUMERICAL = BASE_NUMERICAL + WEATHER_NUMERICAL
FEATURES = CATEGORICAL + NUMERICAL

assert len(FEATURES) == 40

def to_model_pandas(spark_df):
    return spark_df.select(
        *[F.col(c).cast("string").alias(c) for c in CATEGORICAL],
        *[F.col(c).cast("float").alias(c) for c in NUMERICAL],
        F.col("delay_label").cast("int").alias("delay_label")
    ).toPandas()

source = spark.table(SOURCE)

train_pd = to_model_pandas(
    source.filter(F.col("flight_date") < "2025-09-01")
)

assert len(train_pd) == 4592366

for c in CATEGORICAL:
    train_pd[c] = train_pd[c].astype("category")

category_levels = {
    c: train_pd[c].cat.categories
    for c in CATEGORICAL
}

X_train = train_pd[FEATURES]
y_train = train_pd["delay_label"].astype("int32")

# Deterministic validation split:
# 15% for early stopping, 85% for model comparison.
val_source = (
    source.filter(
        (F.col("flight_date") >= "2025-09-01") &
        (F.col("flight_date") < "2025-11-01")
    )
    .withColumn(
        "_bucket",
        F.pmod(
            F.xxhash64(
                "flight_date", "airline",
                "origin_airport", "destination_airport",
                "departure_hour", "departure_minute"
            ),
            F.lit(100)
        )
    )
)

stop_pd = to_model_pandas(
    val_source.filter(F.col("_bucket") < 15)
)

for c in CATEGORICAL:
    stop_pd[c] = pd.Categorical(
        stop_pd[c], categories=category_levels[c]
    )

X_stop = stop_pd[FEATURES]
y_stop = stop_pd["delay_label"].astype("int32")

print("Training rows:", len(X_train))
print("Early-stopping rows:", len(X_stop))
print("Total features:", len(FEATURES))

# COMMAND ----------

boosting_model = xgb.XGBClassifier(
    n_estimators=1200,
    learning_rate=0.025,
    max_depth=5,
    min_child_weight=10,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=2.0,
    scale_pos_weight=1.0,
    objective="binary:logistic",
    eval_metric="aucpr",
    tree_method="hist",
    enable_categorical=True,
    max_cat_to_onehot=8,
    max_cat_threshold=64,
    early_stopping_rounds=60,
    random_state=42,
    n_jobs=4
)

with mlflow.start_run(
    run_name="FlightOps_V2_Boosting_1200_LR0025"
) as run:

    boosting_model.fit(
        X_train,
        y_train,
        eval_set=[(X_stop, y_stop)],
        verbose=False
    )

    mlflow.log_params({
        "model": "XGBoost",
        "version": "V2_boosting_candidate",
        "max_boosting_rounds": 1200,
        "learning_rate": 0.025,
        "max_depth": 5,
        "early_stopping_rounds": 60,
        "scale_pos_weight": 1.0,
        "training_rows": len(X_train)
    })

    mlflow.log_metric(
        "best_iteration",
        boosting_model.best_iteration
    )

    mlflow.xgboost.log_model(
        boosting_model,
        name="xgboost_v2_boosting_candidate"
    )

    boosting_run_id = run.info.run_id

print("=== BOOSTING EXPERIMENT COMPLETE ===")
print("Best iteration:", boosting_model.best_iteration)
print("Best PR-AUC (early stopping):", boosting_model.best_score)
print("MLflow Run ID:", boosting_run_id)

del train_pd, stop_pd, X_train, y_train, X_stop, y_stop
gc.collect()

# COMMAND ----------

from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    accuracy_score, precision_score,
    recall_score, f1_score
)

eval_pd = to_model_pandas(
    val_source.filter(F.col("_bucket") >= 15)
)

for c in CATEGORICAL:
    eval_pd[c] = pd.Categorical(
        eval_pd[c], categories=category_levels[c]
    )

X_eval = eval_pd[FEATURES]
y_eval = eval_pd["delay_label"].astype("int32")

def evaluate_candidate(model, name):

    probabilities = model.predict_proba(X_eval)[:, 1]
    candidates = []

    for threshold in np.arange(0.10, 0.601, 0.01):
        predicted = (probabilities >= threshold).astype(int)

        recall = recall_score(
            y_eval, predicted, zero_division=0
        )

        if recall >= 0.60:
            candidates.append({
                "model": name,
                "threshold": float(threshold),
                "accuracy": accuracy_score(y_eval, predicted),
                "precision": precision_score(
                    y_eval, predicted, zero_division=0
                ),
                "recall": recall,
                "f1": f1_score(
                    y_eval, predicted, zero_division=0
                )
            })

    if not candidates:
        raise ValueError("No threshold achieved 60% recall")

    best = max(
        candidates, key=lambda x: x["accuracy"]
    )

    best["roc_auc"] = roc_auc_score(
        y_eval, probabilities
    )
    best["pr_auc"] = average_precision_score(
        y_eval, probabilities
    )

    return best

# Existing full-data V2 must remain loaded in this notebook
assert "v2_model" in globals(), (
    "Original V2 model is not loaded."
)

original_result = evaluate_candidate(
    v2_model, "V2 Original"
)

boosted_result = evaluate_candidate(
    boosting_model, "V2 More Boosting"
)

comparison = pd.DataFrame([
    original_result,
    boosted_result
])

print("=== XGBOOST V2 BOOSTING COMPARISON ===")
display(comparison.round(4))

with mlflow.start_run(run_id=boosting_run_id):
    mlflow.log_metrics({
        "comparison_roc_auc": boosted_result["roc_auc"],
        "comparison_pr_auc": boosted_result["pr_auc"],
        "comparison_accuracy": boosted_result["accuracy"],
        "comparison_precision": boosted_result["precision"],
        "comparison_recall": boosted_result["recall"],
        "comparison_f1": boosted_result["f1"],
        "comparison_threshold": boosted_result["threshold"]
    })

print("\nPR-AUC improvement:",
      round(
          boosted_result["pr_auc"] -
          original_result["pr_auc"], 4
      ))

# COMMAND ----------

