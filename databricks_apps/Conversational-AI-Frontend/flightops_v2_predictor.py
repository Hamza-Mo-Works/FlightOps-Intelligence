"""FlightOps V2 ORIGINAL (350 trees, LR=.05) retrospective weather inference.

Reads feature references + point-in-time weather through the existing SQL warehouse.
Loads the immutable ORIGINAL V2 native XGBoost model from a separate MLflow release
manifest, preserving the training-time categorical level encodings for XGBoost 3.0.5.
V1's module and model remain unchanged and usable.
"""
from __future__ import annotations

import os
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd

from flightops_backend import run_sql
from flightops_predictor import PredictionUnavailable, model_features

import logging


CATALOG = "flightops_intelligence"
AIRPORT_REFERENCE = f"{CATALOG}.ml.airport_reference_v2"
WEATHER_SLOTS = f"{CATALOG}.silver.metar_weather_slots_15m_v2"
V2_ORIGINAL_RUN_ID = "e93ad3a33e0648d7be81065fdf55659f"

CATEGORICAL = (
    "airline", "origin_airport", "destination_airport", "route"
)
BASE_NUMERICAL = (
    "month", "day_of_week", "is_weekend", "departure_hour",
    "departure_minute", "arrival_hour", "arrival_minute", "distance_miles",
    "airline_prior_flights", "airline_prior_delay_rate",
    "airport_prior_flights", "airport_prior_delay_rate",
    "route_prior_flights", "route_prior_delay_rate",
)
WX_FIELDS = (
    "tmpf", "dwpf", "sknt", "gust", "vsby", "p01i", "skyl1",
    "adverse_reported", "overcast_reported", "available", "age_minutes",
)
WEATHER_NUMERICAL = tuple(
    f"{prefix}_wx_{field}"
    for prefix in ("origin", "dest")
    for field in WX_FIELDS
)
FEATURES = CATEGORICAL + BASE_NUMERICAL + WEATHER_NUMERICAL
assert len(FEATURES) == 40


def _require_sql_utc() -> None:
    # Our weather slot table was created with Spark timezone UTC.
    zone = run_sql("SELECT current_timezone() AS timezone")[0]["timezone"]
    if zone not in ("UTC", "Etc/UTC", "+00:00"):
        raise RuntimeError(
            "The SQL Warehouse session timezone must be UTC for the "
            f"V2 METAR snapshot lookup (found {zone!r})."
        )


@lru_cache(maxsize=352)
def _origin_timezone(airport: str) -> str:
    rows = run_sql(
        f"SELECT timezone FROM {AIRPORT_REFERENCE} WHERE iata = ? LIMIT 2",
        (airport,),
    )
    if len(rows) != 1 or not rows[0]["timezone"]:
        raise PredictionUnavailable("Origin airport has no unique timezone mapping for V2.")
    return str(rows[0]["timezone"])


def _flight_cutoff_utc(flight_date: date, departure: time, origin: str) -> datetime:
    local = datetime.combine(flight_date, departure.replace(tzinfo=None))
    try:
        tz = ZoneInfo(_origin_timezone(origin))
    except ZoneInfoNotFoundError as exc:
        raise PredictionUnavailable("Airport timezone unavailable in the App runtime.") from exc
    # Ambiguous and non-existent times around DST switches must not be guessed.
    earlier = local.replace(tzinfo=tz, fold=0)
    later = local.replace(tzinfo=tz, fold=1)
    if earlier.utcoffset() != later.utcoffset():
        raise PredictionUnavailable(
            "The selected departure time falls in a daylight-saving transition. "
            "Choose an unambiguous scheduled time for this retrospective demonstration."
        )
    return earlier.astimezone(timezone.utc) - timedelta(hours=1)


def _weather_at_cutoff(origin: str, destination: str, cutoff_utc: datetime) -> dict[str, dict]:
    _require_sql_utc()
    # Identical to the notebook: floor the 60-minute predeparture cutoff to
    # its 15-minute weather snapshot; snapshots account for 15 min latency.
    slot = cutoff_utc.replace(
        minute=15 * (cutoff_utc.minute // 15), second=0, microsecond=0
    )
    sql_utc = slot.strftime("%Y-%m-%d %H:%M:%S")
    rows = run_sql(f"""
        SELECT station, observation_utc, tmpf, dwpf, sknt, gust, vsby,
               p01i, skyl1, adverse_reported, overcast_reported
        FROM {WEATHER_SLOTS}
        WHERE station IN (?, ?) AND slot_utc = CAST(? AS TIMESTAMP)
    """, (origin, destination, sql_utc))
    observations: dict[str, dict] = {}
    for row in rows:
        station = str(row["station"])
        if station in observations:
            raise RuntimeError("Duplicate METAR snapshot for a station and 15-minute slot")
        observations[station] = row
    return observations


@lru_cache(maxsize=1)
def _load_v2_release():
    import mlflow
    import xgboost as xgb

    release_run_id = os.getenv("FLIGHTOPS_V2_RELEASE_RUN_ID", "").strip()
    if not release_run_id:
        raise RuntimeError(
            "FLIGHTOPS_V2_RELEASE_RUN_ID is not set; run the V2 release "
            "preparation notebook and set its run ID in app.yaml."
        )

    mlflow.set_tracking_uri("databricks")
    manifest = mlflow.artifacts.load_dict(
        f"runs:/{release_run_id}/v2_release/manifest.json"
    )
    if manifest.get("source_training_run") != V2_ORIGINAL_RUN_ID:
        raise RuntimeError("V2 release manifest does not point to the ORIGINAL V2 run")
    if float(manifest.get("threshold", -1)) != 0.2157:
        raise RuntimeError("Unexpected decision threshold for original V2")
    if manifest.get("feature_order") != list(FEATURES):
        raise RuntimeError("V2 release feature order mismatch")
    if manifest.get("categorical_columns") != list(CATEGORICAL):
        raise RuntimeError("V2 release categorical schema mismatch")
    if manifest.get("xgboost_version") != xgb.__version__:
        logging.warning(
            "XGBoost version difference: manifest=%s, app=%s. "
            "Attempting model compatibility load.",
            manifest.get("xgboost_version"),
            xgb.__version__
        )
    levels = manifest.get("category_levels", {})
    if not all(levels.get(column) for column in CATEGORICAL):
        raise RuntimeError("V2 release manifest is missing categorical levels")

    # Native XGBoost load avoids the notebook-defined PythonModel method-binding
    # problem previously encountered with the V1 MLflow pyfunc wrapper.
    model = mlflow.xgboost.load_model(manifest["model_uri"])
    if not hasattr(model, "predict_proba"):
        raise RuntimeError("V2 model artifact is not an XGBClassifier")
    model_names = model.get_booster().feature_names
    if model_names is not None and model_names != list(FEATURES):
        raise RuntimeError("V2 XGBoost model feature order differs from release manifest")
    return model, manifest


def predict_delay_v2(
    flight_date: date,
    airline: str,
    origin: str,
    destination: str,
    scheduled_departure: time,
    scheduled_arrival: time,
) -> dict[str, Any]:
    # Identical BTS, route, historic-rate, and date encodings as the working V1
    # inference code; only the weather features and model selection differ.
    df = model_features(
        flight_date, airline, origin, destination,
        scheduled_departure, scheduled_arrival,
    )
    cutoff_utc = _flight_cutoff_utc(flight_date, scheduled_departure, origin)
    observations = _weather_at_cutoff(origin, destination, cutoff_utc)

    details: dict[str, dict[str, Any]] = {}
    for prefix, station in (("origin", origin), ("dest", destination)):
        obs = observations.get(station)
        for field in WX_FIELDS:
            col = f"{prefix}_wx_{field}"
            if field == "available":
                df[col] = np.float32(1 if obs else 0)
            elif field == "age_minutes":
                if obs and obs.get("observation_utc") is not None:
                    observed = datetime.fromisoformat(str(obs["observation_utc"]))
                    if observed.tzinfo is None:
                        observed = observed.replace(tzinfo=timezone.utc)
                    else:
                        observed = observed.astimezone(timezone.utc)
                    age = (cutoff_utc - observed).total_seconds() / 60.0
                    if age < 15 or age > 211:
                        raise RuntimeError("METAR observation falls outside the V2 feature cutoff")
                    df[col] = np.float32(age)
                else:
                    df[col] = np.float32("nan")
            else:
                val = obs.get(field) if obs else None
                df[col] = pd.to_numeric(
                    pd.Series([val]), errors="coerce"
                ).astype("float32").iloc[0]
        details[prefix] = {
            "station": station,
            "available": bool(obs),
            "observation_utc": str(obs["observation_utc"]) if obs else None,
        }

    model, manifest = _load_v2_release()
    for col in CATEGORICAL:
        # XGBoost 3.0 has NO automatic category recoding. The exact training
        # categories must be restored to avoid incorrect integer category IDs.
        df[col] = pd.Categorical(
            df[col].astype("string"),
            categories=manifest["category_levels"][col],
        )
        if bool(df[col].isna().any()):
            raise PredictionUnavailable(
                f"{col} is outside the categories seen during V2 training."
            )
    for col in BASE_NUMERICAL + WEATHER_NUMERICAL:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")

    probability = float(model.predict_proba(df[list(FEATURES)])[0, 1])
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise RuntimeError("V2 returned an invalid delay probability")
    threshold = float(manifest["threshold"])
    return {
        "probability": probability,
        "alert": probability >= threshold,
        "threshold": threshold,
        "route": f"{origin} → {destination}",
        "distance_miles": float(df.iloc[0]["distance_miles"]),
        "model_uri": manifest["model_uri"],
        "weather": details,
        "prediction_cutoff_utc": cutoff_utc.isoformat(),
        "version": "V2 Original — BTS + historical weather",
    }
