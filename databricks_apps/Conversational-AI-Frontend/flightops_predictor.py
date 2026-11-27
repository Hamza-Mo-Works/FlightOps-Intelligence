"""FlightOps V1 experimental arrival-delay inference.

- Reads precomputed, point-in-time 2025 features via the existing SQL Warehouse.
- Loads the EXACT evaluated MLflow pyfunc package once per app process.
- Never requires a user to supply six historical feature values.
- Retrospective 2025 demo only: the 2025 feature lookup is not live data.
"""

from __future__ import annotations

import os
import re
from datetime import date, time
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from flightops_backend import run_sql

CATALOG = "flightops_intelligence"
LOOKUP = f"{CATALOG}.ml.flight_delay_inference_lookup_v1"
CALENDAR = f"{CATALOG}.ml.flight_delay_calendar_v1"
DEFAULT_MODEL_URI = "models:/m-f10dc240e3e942dda083f5c71f4f5a31"
MODEL_THRESHOLD = 0.2229

CATEGORICAL = ("airline", "origin_airport", "destination_airport", "route")
NUMERICAL = (
    "month", "day_of_week", "is_weekend", "departure_hour",
    "departure_minute", "arrival_hour", "arrival_minute", "distance_miles",
    "airline_prior_flights", "airline_prior_delay_rate",
    "airport_prior_flights", "airport_prior_delay_rate",
    "route_prior_flights", "route_prior_delay_rate",
)
FEATURES = CATEGORICAL + NUMERICAL


class PredictionUnavailable(ValueError):
    """Unsupported flight, missing inference reference, or invalid input."""


def _check_month(month: int) -> None:
    if type(month) is not int or not 1 <= month <= 12:
        raise PredictionUnavailable("Select a date in 2025.")


def _check_code(code: str) -> str:
    if not isinstance(code, str) or not re.fullmatch(r"[A-Z0-9]{2,4}", code):
        raise PredictionUnavailable("Invalid airline or airport code.")
    return code


def available_airlines(month: int) -> list[str]:
    _check_month(month)
    return [r["airline"] for r in run_sql(
        f"SELECT DISTINCT airline FROM {LOOKUP} WHERE month = ? ORDER BY airline",
        (month,),
    )]


def available_origins(month: int, airline: str) -> list[str]:
    _check_month(month)
    airline = _check_code(airline)
    return [r["origin_airport"] for r in run_sql(
        f"SELECT DISTINCT origin_airport FROM {LOOKUP} "
        "WHERE month = ? AND airline = ? ORDER BY origin_airport",
        (month, airline),
    )]


def available_destinations(month: int, airline: str, origin: str) -> list[str]:
    _check_month(month)
    airline, origin = _check_code(airline), _check_code(origin)
    return [r["destination_airport"] for r in run_sql(
        f"SELECT DISTINCT destination_airport FROM {LOOKUP} "
        "WHERE month = ? AND airline = ? AND origin_airport = ? "
        "ORDER BY destination_airport",
        (month, airline, origin),
    )]


def model_features(
    flight_date: date,
    airline: str,
    origin: str,
    destination: str,
    scheduled_departure: time,
    scheduled_arrival: time,
) -> pd.DataFrame:
    """Build EXACT model feature order using persisted training-data lookups.

    Prior rates are from *earlier months*, not the target month or flight.
    The calendar lookup preserves training-time weekday/weekend encodings.
    Scheduled times are local airport clock values, consistent with BTS.
    """
    if not isinstance(flight_date, date) or not date(2025, 11, 1) <= flight_date <= date(2025, 12, 31):
        raise PredictionUnavailable("V1 inference demo is limited to the held-out November–December 2025 period.")
    if not isinstance(scheduled_departure, time) or not isinstance(scheduled_arrival, time):
        raise PredictionUnavailable("Enter the scheduled departure and arrival times.")
    airline, origin, destination = map(_check_code, (airline, origin, destination))
    if origin == destination:
        raise PredictionUnavailable("Origin and destination must be different.")

    rows = run_sql(f"""
        SELECT l.month, l.route, l.distance_miles,
               l.airline_prior_flights, l.airline_prior_delay_rate,
               l.airport_prior_flights, l.airport_prior_delay_rate,
               l.route_prior_flights, l.route_prior_delay_rate,
               c.day_of_week, c.is_weekend
        FROM {LOOKUP} l
        INNER JOIN {CALENDAR} c ON l.month = c.month
        WHERE c.flight_date = CAST(? AS DATE)
          AND l.airline = ?
          AND l.origin_airport = ?
          AND l.destination_airport = ?
        LIMIT 2
    """, (flight_date.isoformat(), airline, origin, destination))

    if not rows:
        raise PredictionUnavailable(
            "No 2025 feature reference for this airline and route in the selected month. "
            "Choose a different historical route or month."
        )
    if len(rows) != 1:
        raise RuntimeError("Inference lookup contains duplicate month/airline/route keys")
    ref = rows[0]
    if ref["distance_miles"] is None or float(ref["distance_miles"]) <= 0:
        raise PredictionUnavailable("No valid route distance is available for this route.")

    record: dict[str, Any] = {
        "airline": airline,
        "origin_airport": origin,
        "destination_airport": destination,
        "route": str(ref["route"]),
        "month": ref["month"],
        "day_of_week": ref["day_of_week"],
        "is_weekend": ref["is_weekend"],
        "departure_hour": scheduled_departure.hour,
        "departure_minute": scheduled_departure.minute,
        "arrival_hour": scheduled_arrival.hour,
        "arrival_minute": scheduled_arrival.minute,
        "distance_miles": ref["distance_miles"],
        "airline_prior_flights": ref["airline_prior_flights"],
        "airline_prior_delay_rate": ref["airline_prior_delay_rate"],
        "airport_prior_flights": ref["airport_prior_flights"],
        "airport_prior_delay_rate": ref["airport_prior_delay_rate"],
        "route_prior_flights": ref["route_prior_flights"],
        "route_prior_delay_rate": ref["route_prior_delay_rate"],
    }
    df = pd.DataFrame([record], columns=list(FEATURES))
    for column in NUMERICAL:
        # The packaged model's numerical feature signature uses float32.
        # NaN intentionally represents unavailable prior-month rates (January).
        df[column] = pd.to_numeric(df[column], errors="coerce").astype("float32")
    for column in CATEGORICAL:
        df[column] = df[column].astype(str)
    return df


@lru_cache(maxsize=2)
def _load_model(model_uri: str):
    import mlflow
    mlflow.set_tracking_uri("databricks")
    return mlflow.pyfunc.load_model(model_uri)


def predict_delay(
    flight_date: date,
    airline: str,
    origin: str,
    destination: str,
    scheduled_departure: time,
    scheduled_arrival: time,
) -> dict[str, Any]:
    df = model_features(
        flight_date, airline, origin, destination,
        scheduled_departure, scheduled_arrival,
    )
    uri = os.getenv("FLIGHTOPS_ML_MODEL_URI", DEFAULT_MODEL_URI)
    # MLflow's notebook-defined PythonModel can be incorrectly rebound when
    # loaded in an App using a different Python/cloudpickle environment.
    # Reuse the exact serialized estimator, training categories and threshold,
    # bypassing only the problematic PythonModel.predict wrapper.
    packaged = _load_model(uri).unwrap_python_model()
    prepared = df.copy()
    for column in packaged.categorical:
        prepared[column] = pd.Categorical(
            prepared[column].astype("string"),
            categories=packaged.categories[column],
        )
    for column in packaged.numerical:
        prepared[column] = pd.to_numeric(
            prepared[column], errors="raise"
        ).astype("float32")
    ordered_features = list(packaged.categorical) + list(packaged.numerical)
    probabilities = packaged.estimator.predict_proba(
        prepared[ordered_features]
    )[:, 1]
    result = pd.DataFrame({
        "delay_probability": probabilities.astype("float64"),
        "delay_alert": (probabilities >= packaged.threshold).astype("int64"),
    })
    if not isinstance(result, pd.DataFrame) or len(result) != 1 or not {
        "delay_probability", "delay_alert"
    }.issubset(result.columns):
        raise RuntimeError("Packaged MLflow model returned an unexpected output schema")
    probability = float(result.iloc[0]["delay_probability"])
    alert = int(result.iloc[0]["delay_alert"])
    if not np.isfinite(probability) or not 0 <= probability <= 1 or alert not in (0, 1):
        raise RuntimeError("Model returned an invalid delay probability or alert")
    return {
        "probability": probability,
        "alert": bool(alert),
        "threshold": MODEL_THRESHOLD,
        "route": f"{origin} → {destination}",
        "distance_miles": float(df.iloc[0]["distance_miles"]),
        "model_uri": uri,
    }
