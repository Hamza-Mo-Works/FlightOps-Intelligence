# Weather inference features

The V2 predictor extends four categorical and fourteen numerical BTS features
with eleven weather fields for each of origin and destination: forty features
in total. Field suffixes are tmpf, dwpf, sknt, gust, vsby, p01i, skyl1,
adverse_reported, overcast_reported, available and age_minutes.

Departure is interpreted in the origin airport timezone. The inference cutoff
is one hour before scheduled departure in UTC. Lookup floors that cutoff to a
15-minute snapshot slot and reads `silver.metar_weather_slots_15m_v2` using station
and slot parameters. The SQL session must be UTC.

Missing snapshots set availability to zero and preserve numerical missingness.
The predictor checks observed weather ages against its 15–211 minute guard.
This guard is inference behavior; validation of upstream snapshot construction
is a separate data check. Raw measurement units must follow the source ingestion
and feature-engineering mapping; do not silently convert values in the UI.

The tests exercise UTC conversion, slot selection, duplicate station rejection,
missing-weather inputs and age rejection. They use bounded observations rather
than fetching a live weather service.
