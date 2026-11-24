# Databricks notebook source
# MAGIC %md
# MAGIC # Phase 15.1 — Weather Data Readiness
# MAGIC
# MAGIC Inspect BTS flight timestamps, airport coverage, and existing
# MAGIC ML features before integrating historical METAR observations.
# MAGIC
# MAGIC Goal: prepare accurate airport and UTC timestamp mapping
# MAGIC without changing the existing V1 pipeline.

# COMMAND ----------

from pyspark.sql import functions as F

BRONZE = "flightops_intelligence.bronze.bts_flights_raw"
SILVER = "flightops_intelligence.silver.bts_flights_clean"
ML = "flightops_intelligence.ml.flight_delay_features_v1_history"

# 1. Inspect time-related and airport-related fields
keywords = [
    "date", "time", "hour", "dep", "arr",
    "origin", "dest", "airport"
]

for name, table in [
    ("BRONZE", BRONZE),
    ("SILVER", SILVER),
    ("ML", ML)
]:
    df = spark.table(table)

    print(f"\n=== {name}: RELEVANT COLUMNS ===")

    for column, dtype in df.dtypes:
        if any(k in column.lower() for k in keywords):
            print(f"{column}: {dtype}")

# 2. Identify the busiest airports in our ML dataset
flights = spark.table(ML)

origins = flights.select(
    F.col("origin_airport").alias("airport")
)

destinations = flights.select(
    F.col("destination_airport").alias("airport")
)

airport_counts = (
    origins.unionByName(destinations)
    .groupBy("airport")
    .agg(F.count("*").alias("flight_movements"))
    .orderBy(F.desc("flight_movements"))
)

print("\n=== TOP 20 AIRPORTS ===")
airport_counts.show(20, truncate=False)

print("\nTotal airports:", airport_counts.count())
print(
    "Spark session timezone:",
    spark.conf.get("spark.sql.session.timeZone")
)

# 3. Verify flight scheduling features
print("\n=== SAMPLE ML RECORDS ===")

flights.select(
    "flight_date",
    "airline",
    "origin_airport",
    "destination_airport",
    "departure_hour",
    "departure_minute",
    "arrival_hour",
    "arrival_minute"
).limit(5).show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Phase 15.2 — Airport Mapping
# MAGIC
# MAGIC Map BTS airport codes to ICAO identifiers and timezones.
# MAGIC
# MAGIC Validate airport coverage before converting scheduled departure
# MAGIC times to UTC and integrating historical METAR observations.

# COMMAND ----------

# MAGIC %pip install airportsdata

# COMMAND ----------

# MAGIC %restart_python

# COMMAND ----------

import airportsdata
from pyspark.sql import functions as F

ML = "flightops_intelligence.ml.flight_delay_features_v1_history"

flights = spark.table(ML)

airports = (
    flights.select(
        F.col("origin_airport").alias("iata")
    )
    .unionByName(
        flights.select(
            F.col("destination_airport").alias("iata")
        )
    )
    .distinct()
)

airport_codes = [
    row["iata"]
    for row in airports.collect()
]

reference = airportsdata.load("IATA")

mapping = []
missing = []

for code in airport_codes:

    info = reference.get(code)

    if not info or not info.get("tz"):
        missing.append(code)
        continue

    mapping.append({
        "iata": code,
        "icao": info.get("icao"),
        "timezone": info.get("tz"),
        "latitude": info.get("lat"),
        "longitude": info.get("lon"),
        "country": info.get("country")
    })

print("=== AIRPORT MAPPING ===")
print("Total BTS airports:", len(airport_codes))
print("Mapped airports:", len(mapping))
print("Missing mappings:", len(missing))
print("Missing codes:", sorted(missing))

mapping_df = spark.createDataFrame(mapping)

mapping_df.orderBy("iata").show(20, truncate=False)

print("\n=== TOP AIRPORT EXAMPLES ===")

mapping_df.filter(
    F.col("iata").isin("JFK", "LAX", "ORD", "DFW", "DEN")
).show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Phase 15.3 — Weather Source Integration
# MAGIC
# MAGIC Persist the airport/timezone mapping and validate historical
# MAGIC METAR observations for selected airports before full ingestion.

# COMMAND ----------

TABLE = "flightops_intelligence.ml.airport_reference_v2"

if not spark.catalog.tableExists(TABLE):
    (
        mapping_df
        .select(
            "iata", "icao", "timezone",
            "latitude", "longitude", "country"
        )
        .dropDuplicates(["iata"])
        .write
        .format("delta")
        .mode("append")
        .saveAsTable(TABLE)
    )
    print("CREATED:", TABLE)
else:
    print("ALREADY EXISTS:", TABLE)

print("Airport mapping rows:", spark.table(TABLE).count())

# COMMAND ----------

import pandas as pd
from io import StringIO
from urllib.parse import urlencode
from urllib.request import Request, urlopen

URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"

params = [
    ("station", "JFK"),
    ("station", "ORD"),
    ("station", "LAX"),
    ("year1", 2025),
    ("month1", 7),
    ("day1", 1),
    ("year2", 2025),
    ("month2", 7),
    ("day2", 4),
    ("tz", "Etc/UTC"),
    ("format", "onlycomma"),
    ("missing", "M"),
    ("report_type", 3),
    ("report_type", 4),
]

for field in [
    "tmpf", "dwpf", "sknt", "gust",
    "vsby", "p01i", "skyc1", "skyl1",
    "wxcodes"
]:
    params.append(("data", field))

request = Request(
    URL + "?" + urlencode(params),
    headers={"User-Agent": "FlightOpsIntelligence/1.0"}
)

with urlopen(request, timeout=90) as response:
    content = response.read().decode("utf-8")

weather_sample = pd.read_csv(
    StringIO(content),
    comment="#",
    na_values=["M"]
)

assert {"station", "valid"}.issubset(weather_sample.columns), (
    f"Unexpected response: {content[:300]}"
)

assert not weather_sample.empty, "No METAR records returned"

weather_sample["valid"] = pd.to_datetime(
    weather_sample["valid"],
    utc=True
)

print("=== METAR SAMPLE ===")
print("Records:", len(weather_sample))
print("Stations:", sorted(weather_sample["station"].unique().tolist()))
print("Columns:", weather_sample.columns.tolist())

display(weather_sample.head(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Phase 15.4 — Historical METAR Ingestion
# MAGIC
# MAGIC Download historical METAR observations for all mapped airports.
# MAGIC
# MAGIC Use quarterly date windows and batches of 10 stations.
# MAGIC Save original CSV responses to the Landing Volume.
# MAGIC Completed batches are reused if ingestion is restarted.

# COMMAND ----------

import os
import time
from pathlib import Path
from datetime import date
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

REFERENCE = "flightops_intelligence.ml.airport_reference_v2"
BASE_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"

LANDING = Path(
    "/Volumes/flightops_intelligence/landing/raw_files/metar_2025"
)
LANDING.mkdir(parents=True, exist_ok=True)

STATIONS = sorted(
    row["iata"]
    for row in spark.table(REFERENCE)
        .select("iata")
        .distinct()
        .collect()
)

FIELDS = [
    "tmpf", "dwpf", "sknt", "gust",
    "vsby", "p01i", "skyc1", "skyl1", "wxcodes"
]

# Include boundary dates needed for UTC conversions
WINDOWS = [
    ("Q1", date(2024, 12, 31), date(2025, 4, 1)),
    ("Q2", date(2025, 4, 1), date(2025, 7, 1)),
    ("Q3", date(2025, 7, 1), date(2025, 10, 1)),
    ("Q4", date(2025, 10, 1), date(2026, 1, 2)),
]

BATCH_SIZE = 10

def download_metar(stations, start, end):
    params = (
        [("station", s) for s in stations]
        + [
            ("year1", start.year),
            ("month1", start.month),
            ("day1", start.day),
            ("year2", end.year),
            ("month2", end.month),
            ("day2", end.day),
            ("tz", "Etc/UTC"),
            ("format", "onlycomma"),
            ("missing", "M"),
            ("report_type", 3),
            ("report_type", 4),
        ]
        + [("data", f) for f in FIELDS]
    )

    req = Request(
        BASE_URL + "?" + urlencode(params),
        headers={"User-Agent": "FlightOpsIntelligence/1.0"}
    )

    for attempt in range(3):
        try:
            with urlopen(req, timeout=120) as response:
                content = response.read()

            # Verify CSV schema; never save an HTTP error as weather data
            lines = content.decode("utf-8-sig").splitlines()
            header = next(
                (line for line in lines
                 if line.strip() and not line.startswith("#")),
                ""
            )

            if not header.startswith("station,valid,"):
                raise ValueError(
                    f"Unexpected METAR response: {header[:150]}"
                )

            return content

        except (HTTPError, URLError, TimeoutError, ValueError):
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


assert len(STATIONS) == 352, "Unexpected airport count"

completed = 0
skipped = 0
failures = []

for quarter, start, end in WINDOWS:
    for i in range(0, len(STATIONS), BATCH_SIZE):

        stations = STATIONS[i:i + BATCH_SIZE]
        batch_number = i // BATCH_SIZE + 1

        target = LANDING / f"metar_{quarter}_batch_{batch_number:03d}.csv"

        if target.exists() and target.stat().st_size > 100:
            skipped += 1
            continue

        try:
            content = download_metar(stations, start, end)

            temp = target.with_suffix(".tmp")
            with open(temp, "wb") as f:
                f.write(content)

            os.replace(temp, target)
            completed += 1

            if completed % 10 == 0:
                print(f"Downloaded {completed} new batches")

            # Respect the public service
            time.sleep(1)

        except Exception as exc:
            failures.append((quarter, batch_number, str(exc)))
            print(f"FAILED: {quarter} batch {batch_number}: {exc}")

print("\n=== METAR INGESTION SUMMARY ===")
print("Airports requested:", len(STATIONS))
print("New batches:", completed)
print("Previously completed:", skipped)
print("Failed batches:", len(failures))
print("Saved CSV files:", len(list(LANDING.glob("*.csv"))))
print("Landing location:", LANDING)

if failures:
    print("\nFailed batches (rerun this cell to retry):")
    for item in failures:
        print(item)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Phase 15.5 — Bronze Weather Ingestion
# MAGIC
# MAGIC Ingest historical METAR CSV files into Bronze Delta.
# MAGIC
# MAGIC Preserve source observations, validate schema and airport coverage,
# MAGIC and prepare the data for Silver weather processing.

# COMMAND ----------

from pyspark.sql import functions as F
from pathlib import Path

LANDING = Path(
    "/Volumes/flightops_intelligence/landing/raw_files/metar_2025"
)

BRONZE = "flightops_intelligence.bronze.metar_weather_raw"

files = list(LANDING.glob("*.csv"))

print("CSV files found:", len(files))
assert len(files) == 144, "Expected 144 weather files"

EXPECTED_COLUMNS = [
    "station", "valid",
    "tmpf", "dwpf", "sknt", "gust",
    "vsby", "p01i", "skyc1", "skyl1",
    "wxcodes"
]

if not spark.catalog.tableExists(BRONZE):

    weather_raw = (
        spark.read
        .format("csv")
        .option("header", "true")
        .option("comment", "#")
        .option("inferSchema", "false")
        .option("enforceSchema", "false")
        .option("mode", "FAILFAST")
        .option("nullValue", "M")
        .load(str(LANDING / "*.csv"))
    )

    assert weather_raw.columns == EXPECTED_COLUMNS, (
        f"Unexpected schema: {weather_raw.columns}"
    )

    weather_raw = (
        weather_raw
        .withColumn(
            "_source_system",
            F.lit("Iowa Environmental Mesonet")
        )
        .withColumn(
            "_ingestion_timestamp",
            F.current_timestamp()
        )
    )

    (
        weather_raw.write
        .format("delta")
        .mode("append")
        .saveAsTable(BRONZE)
    )

    print("CREATED:", BRONZE)

else:
    print("ALREADY EXISTS — no duplicate ingestion:", BRONZE)


# Validate persisted Bronze data
df = spark.table(BRONZE)

summary = df.agg(
    F.count("*").alias("total_observations"),
    F.countDistinct("station").alias("stations"),
    F.min("valid").alias("first_observation"),
    F.max("valid").alias("last_observation"),
    F.sum(
        F.when(
            F.col("station").isNull() |
            F.col("valid").isNull(),
            1
        ).otherwise(0)
    ).alias("missing_keys")
)

print("\n=== BRONZE WEATHER SUMMARY ===")
summary.show(truncate=False)

print("\n=== SAMPLE WEATHER RECORDS ===")
df.select(*EXPECTED_COLUMNS).show(5, truncate=False)

print("\n=== WEATHER COVERAGE — TOP AIRPORTS ===")

df.groupBy("station").count().filter(
    F.col("station").isin(
        "ORD", "DEN", "ATL", "DFW", "JFK",
        "LAX", "PHX", "SEA", "SFO", "MCO"
    )
).orderBy(F.desc("count")).show(10, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Phase 15.6 — Silver Weather Processing
# MAGIC
# MAGIC Standardize UTC observation timestamps and METAR weather fields.
# MAGIC Preserve raw observations, evaluate missing values and duplicate timestamps,
# MAGIC and prepare the weather data for V2 feature engineering.

# COMMAND ----------

from pyspark.sql import functions as F

BRONZE = "flightops_intelligence.bronze.metar_weather_raw"
SILVER_V2 = "flightops_intelligence.silver.metar_weather_clean_v2"

assert spark.conf.get("spark.sql.session.timeZone") in (
    "UTC", "Etc/UTC"
), "Spark session must use UTC for weather timestamp processing"

NUMERIC_FIELDS = [
    "tmpf", "dwpf", "sknt", "gust",
    "vsby", "p01i", "skyl1"
]

if not spark.catalog.tableExists(SILVER_V2):

    df = spark.table(BRONZE)

    weather = df.select(
        F.upper(F.trim(F.col("station"))).alias("station"),
        F.to_timestamp(
            F.col("valid"), "yyyy-MM-dd HH:mm"
        ).alias("observation_utc"),

        *[
            F.expr(
                f"try_cast(`{c}` AS DOUBLE)"
            ).alias(c)
            for c in NUMERIC_FIELDS
        ],

        F.col("skyc1").alias("cloud_cover"),
        F.col("wxcodes").alias("weather_codes"),
        F.col("_source_system"),
        F.col("_ingestion_timestamp")
    )

    (
        weather.write
        .format("delta")
        .mode("append")
        .saveAsTable(SILVER_V2)
    )

    print("CREATED:", SILVER_V2)

else:
    print("ALREADY EXISTS:", SILVER_V2)


# Validate Silver weather data
silver = spark.table(SILVER_V2)

summary = silver.agg(
    F.count("*").alias("total_rows"),
    F.countDistinct("station").alias("stations"),
    F.min("observation_utc").alias("first_observation"),
    F.max("observation_utc").alias("last_observation"),
    F.sum(
        F.when(
            F.col("observation_utc").isNull(), 1
        ).otherwise(0)
    ).alias("invalid_timestamps")
)

print("\n=== SILVER V2 SUMMARY ===")
summary.show(truncate=False)

print("\n=== MISSING WEATHER VALUES ===")

silver.select([
    F.round(
        F.avg(F.col(c).isNull().cast("double")) * 100, 2
    ).alias(c + "_missing_pct")
    for c in NUMERIC_FIELDS
]).show(truncate=False)

print("\n=== DUPLICATE STATION/TIMESTAMP KEYS ===")

duplicates = (
    silver.groupBy("station", "observation_utc")
    .count()
    .filter(F.col("count") > 1)
)

print("Duplicate keys:", duplicates.count())

# COMMAND ----------

