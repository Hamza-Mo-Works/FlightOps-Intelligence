# Databricks notebook source
# Databricks notebook source
# MAGIC %md
# MAGIC # Phase 14.1 — V1 Inference Reference Tables
# MAGIC Create compact, read-only feature lookups from the 2025 training source.
# MAGIC Historical statistics come from the EXISTING leakage-controlled feature table;
# MAGIC this notebook does not train, retrain, or overwrite any model.

# COMMAND ----------
from pyspark.sql import functions as F

SOURCE = "flightops_intelligence.ml.flight_delay_features_v1_history"
LOOKUP = "flightops_intelligence.ml.flight_delay_inference_lookup_v1"
CALENDAR = "flightops_intelligence.ml.flight_delay_calendar_v1"

src = spark.table(SOURCE)

if not spark.catalog.tableExists(LOOKUP):
    lookup = (
        src.groupBy("month", "airline", "origin_airport", "destination_airport", "route")
        .agg(
            F.max("distance_miles").alias("distance_miles"),
            F.max("airline_prior_flights").alias("airline_prior_flights"),
            F.max("airline_prior_delay_rate").alias("airline_prior_delay_rate"),
            F.max("airport_prior_flights").alias("airport_prior_flights"),
            F.max("airport_prior_delay_rate").alias("airport_prior_delay_rate"),
            F.max("route_prior_flights").alias("route_prior_flights"),
            F.max("route_prior_delay_rate").alias("route_prior_delay_rate"),
            F.count("*").alias("support_flights"),
        )
        .withColumn("month", F.col("month").cast("int"))
    )
    lookup.write.format("delta").mode("append").saveAsTable(LOOKUP)
    print("CREATED", LOOKUP)
else:
    print("EXISTS (not overwritten):", LOOKUP)

if not spark.catalog.tableExists(CALENDAR):
    calendar = (
        src.groupBy("flight_date")
        .agg(
            F.first("month", ignorenulls=True).cast("int").alias("month"),
            F.first("day_of_week", ignorenulls=True).alias("day_of_week"),
            F.first("is_weekend", ignorenulls=True).alias("is_weekend"),
        )
    )
    calendar.write.format("delta").mode("append").saveAsTable(CALENDAR)
    print("CREATED", CALENDAR)
else:
    print("EXISTS (not overwritten):", CALENDAR)

print("Calendar dates:", spark.table(CALENDAR).count())
print("Lookup rows:", spark.table(LOOKUP).count())
print("Feature lookup ready.")


# COMMAND ----------

