# Databricks notebook source
# MAGIC %md
# MAGIC # Phase 15.7 — Weather Feature Engineering V2
# MAGIC
# MAGIC Deduplicate METAR observations, construct leakage-safe 15-minute
# MAGIC weather snapshots, and enrich existing ML features with departure
# MAGIC and destination weather.
# MAGIC
# MAGIC All outputs are new V2 Delta tables. V1 remains unchanged.

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window

SOURCE = "flightops_intelligence.silver.metar_weather_clean_v2"
CLEAN = "flightops_intelligence.silver.metar_weather_dedup_v2"
SLOTS = "flightops_intelligence.silver.metar_weather_slots_15m_v2"

spark.conf.set("spark.sql.session.timeZone", "UTC")

if not spark.catalog.tableExists(CLEAN):
    raw = spark.table(SOURCE).filter(
        F.col("station").isNotNull() &
        F.col("observation_utc").isNotNull()
    )

    quality = sum(
        F.col(c).isNotNull().cast("int")
        for c in ["tmpf", "dwpf", "sknt", "vsby", "p01i", "skyl1"]
    )

    window = Window.partitionBy(
        "station", "observation_utc"
    ).orderBy(
        F.desc("quality"),
        F.desc("_ingestion_timestamp"),
        F.asc_nulls_last("cloud_cover"),
        F.asc_nulls_last("weather_codes")
    )

    clean = (
        raw.withColumn("quality", quality)
        .withColumn("_rn", F.row_number().over(window))
        .filter(F.col("_rn") == 1)
        .drop("_rn", "quality")
    )

    clean.write.format("delta").mode("append").saveAsTable(CLEAN)
    print("CREATED:", CLEAN)

if not spark.catalog.tableExists(SLOTS):
    w = Window.partitionBy("station").orderBy("observation_utc")

    weather = (
        spark.table(CLEAN)
        .withColumn(
            "available_utc",
            F.expr("observation_utc + INTERVAL 15 MINUTES")
        )
        .withColumn(
            "next_available_utc",
            F.lead("available_utc").over(w)
        )
    )

    seconds = F.unix_timestamp("available_utc")

    weather = (
        weather
        .withColumn(
            "first_slot",
            (F.ceil(seconds / 900) * 900).cast("long")
        )
        .withColumn(
            "last_slot",
            (
                F.floor(
                    F.least(
                        F.coalesce(
                            F.unix_timestamp("next_available_utc") - 1,
                            seconds + 10800
                        ),
                        seconds + 10800
                    ) / 900
                ) * 900
            ).cast("long")
        )
    )

    slots = (
        weather
        .withColumn(
            "slot_seconds",
            F.explode(
                F.when(
                    F.col("first_slot") <= F.col("last_slot"),
                    F.sequence(
                        "first_slot", "last_slot",
                        F.lit(900).cast("long")
                    )
                ).otherwise(
                    F.expr("cast(array() as array<bigint>)")
                )
            )
        )
        .withColumn(
            "slot_utc",
            F.from_unixtime("slot_seconds").cast("timestamp")
        )
        .withColumn(
            "adverse_reported",
            F.col("weather_codes").rlike("RA|SN|TS|DZ|FG").cast("int")
        )
        .withColumn(
            "overcast_reported",
            F.col("cloud_cover").isin("BKN", "OVC", "VV").cast("int")
        )
        .select(
            "station", "slot_utc", "observation_utc",
            "tmpf", "dwpf", "sknt", "gust",
            "vsby", "p01i", "skyl1",
            "adverse_reported", "overcast_reported"
        )
    )

    slots.write.format("delta").mode("append").saveAsTable(SLOTS)
    print("CREATED:", SLOTS)

print("Deduplicated weather rows:", spark.table(CLEAN).count())
print("Weather snapshot rows:", spark.table(SLOTS).count())

# COMMAND ----------

from pyspark.sql import functions as F

V1 = "flightops_intelligence.ml.flight_delay_features_v1_history"
AIRPORTS = "flightops_intelligence.ml.airport_reference_v2"
SLOTS = "flightops_intelligence.silver.metar_weather_slots_15m_v2"
V2 = "flightops_intelligence.ml.flight_delay_features_v2_weather"

WX_FIELDS = [
    "tmpf", "dwpf", "sknt", "gust",
    "vsby", "p01i", "skyl1",
    "adverse_reported", "overcast_reported"
]

if not spark.catalog.tableExists(V2):

    airport_reference = (
        spark.table(AIRPORTS)
        .select(
            F.col("iata").alias("_iata"),
            "timezone"
        )
    )

    flights = (
        spark.table(V1)
        .join(
            F.broadcast(airport_reference),
            F.col("origin_airport") == F.col("_iata"),
            "left"
        )
        .drop("_iata")
    )

    # Reconstruct scheduled departure in airport-local time.
    # Using minutes since midnight also handles 24:00.
    local_midnight = F.col("flight_date").cast("timestamp")

    flights = (
        flights
        .withColumn(
            "_local_departure",
            F.from_unixtime(
                F.unix_timestamp(local_midnight) +
                (F.col("departure_hour") * 60 +
                 F.col("departure_minute")) * 60
            ).cast("timestamp")
        )
        .withColumn(
            "scheduled_departure_utc",
            F.to_utc_timestamp(
                F.col("_local_departure"),
                F.col("timezone")
            )
        )
        .withColumn(
            "prediction_cutoff_utc",
            F.expr(
                "scheduled_departure_utc - INTERVAL 60 MINUTES"
            )
        )
        .withColumn(
            "_weather_slot",
            F.from_unixtime(
                F.floor(
                    F.unix_timestamp("prediction_cutoff_utc") / 900
                ) * 900
            ).cast("timestamp")
        )
        .drop("_local_departure")
    )

    weather = spark.table(SLOTS)

    def add_weather(base, airport_column, prefix):
        w = weather.select(
            "station", "slot_utc", "observation_utc",
            *WX_FIELDS
        )

        return (
            base.alias("f")
            .join(
                w.alias("w"),
                (F.col(f"f.{airport_column}") ==
                 F.col("w.station")) &
                (F.col("f._weather_slot") ==
                 F.col("w.slot_utc")),
                "left"
            )
            .select(
                "f.*",
                F.col("w.observation_utc").alias(
                    f"{prefix}_wx_observation_utc"
                ),
                *[
                    F.col(f"w.{c}").alias(f"{prefix}_wx_{c}")
                    for c in WX_FIELDS
                ]
            )
        )

    flights = add_weather(
        flights, "origin_airport", "origin"
    )

    flights = add_weather(
        flights, "destination_airport", "dest"
    )

    for prefix in ["origin", "dest"]:
        flights = (
            flights
            .withColumn(
                f"{prefix}_wx_available",
                F.col(
                    f"{prefix}_wx_observation_utc"
                ).isNotNull().cast("int")
            )
            .withColumn(
                f"{prefix}_wx_age_minutes",
                (
                    F.unix_timestamp("prediction_cutoff_utc") -
                    F.unix_timestamp(
                        f"{prefix}_wx_observation_utc"
                    )
                ) / 60.0
            )
        )

    (
        flights.drop("timezone", "_weather_slot")
        .write.format("delta")
        .mode("append")
        .saveAsTable(V2)
    )

    print("CREATED:", V2)

else:
    print("ALREADY EXISTS:", V2)

# COMMAND ----------

from pyspark.sql import functions as F

v2 = spark.table(
    "flightops_intelligence.ml.flight_delay_features_v2_weather"
)

result = v2.agg(
    F.count("*").alias("flights"),
    F.round(
        F.avg("origin_wx_available") * 100, 2
    ).alias("origin_weather_coverage_pct"),
    F.round(
        F.avg("dest_wx_available") * 100, 2
    ).alias("destination_weather_coverage_pct"),
    F.sum(
        F.when(
            F.col("origin_wx_observation_utc") >
            F.expr("prediction_cutoff_utc - INTERVAL 15 MINUTES"),
            1
        ).otherwise(0)
    ).alias("origin_future_weather_violations"),
    F.sum(
        F.when(
            F.col("dest_wx_observation_utc") >
            F.expr("prediction_cutoff_utc - INTERVAL 15 MINUTES"),
            1
        ).otherwise(0)
    ).alias("dest_future_weather_violations")
)

print("=== V2 FEATURE VALIDATION ===")
result.show(truncate=False)

assert v2.count() == 6879484, "V2 must preserve all eligible flights"

# COMMAND ----------

