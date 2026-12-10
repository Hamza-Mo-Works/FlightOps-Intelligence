# Weather validation procedure

Validate both the upstream weather snapshots and the final model input.

## Inference checks supplied here

- Origin timezone maps to a single reference row.
- Ambiguous/nonexistent daylight-saving departure clocks are rejected.
- SQL Warehouse timezone is UTC.
- Snapshot slots are floored to fifteen minutes.
- A station/slot lookup does not return duplicate station records.
- Zero, one or two available station snapshots preserve one prediction input row.
- Missing measurements remain missing rather than becoming observed zero values.
- Weather age outside the predictor guard prevents prediction.

Run the airport-timezone, weather-as-of, weather-missingness and V2 inference
test files to exercise those source behaviors without a weather API call.

## Environment validation

Before deployment, inspect snapshot-table station/time keys, per-month coverage,
measurement null rates, airport-reference uniqueness and the eligibility of every
observation at its snapshot cutoff. Reconcile feature-table row counts with the
intended flight population. Record observed values from that execution; unit
tests of inference do not establish upstream data completeness or timeliness.
