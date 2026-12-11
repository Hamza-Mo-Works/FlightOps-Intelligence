# End-to-end validation checklist

## Source and data

- Confirm source filenames and expected notebook order.
- Run the supplied bounded Spark transformation tests.
- Reconcile live Bronze attribution and Silver/Gold counts in Databricks.
- Check date coverage, validity nulls, rejected populations and deduplication ties.
- Verify daily, airport/date and carrier/date Gold grain uniqueness.

## Semantics and conversation

- Verify all ten metric definitions and domain mappings.
- Recalculate a ratio-of-sums KPI independently from its additive components.
- Check permitted and rejected filters, dates and ranking limits.
- Compare the app's displayed SQL rows with its narrative.
- Distinguish absent dates from null-valued periods in trend results.

## Models and application

- Confirm target/split definitions and prior-period feature construction.
- Validate actual held-out model metrics in the training environment.
- Confirm V1/V2 input order, runtime compatibility and categorical levels.
- Check timezone transitions, unavailable routes and missing weather.
- Launch the deployed app and exercise both model selectors and all domains.

Record execution date, source revision, environment, dataset range, model URI,
test counts, skips and failures. Do not count skipped checks as passed.
