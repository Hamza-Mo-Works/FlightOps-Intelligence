# Operations runbook

## Data failures

Check the source table and date coverage before downstream execution. For Silver,
inspect typed dates, status flags, validity outcomes and duplicate keys. Reconcile
Gold sums against Silver and confirm date/airport/carrier grain uniqueness.
Use the backfill notebooks' state guards; do not rerun earlier overwrite cells
against an expanded table without understanding their effect.

## Conversational failures

Verify warehouse configuration, identity permissions and semantic metadata first.
Inspect the validated tool request and SQL result, including reporting dates and
observation counts. An unsupported request should be clarified rather than
translated into arbitrary SQL or narrated as a successful result.

## Prediction failures

Check supported dates and route lookup uniqueness. For V2, check airport timezone,
UTC warehouse session, weather snapshot age, release run configuration, feature
order, category levels and library-version compatibility. Keep model permission
failures distinct from input validation errors.

Run local contract tests for source behavior, live table checks in Databricks,
and an application smoke check after deployment. Preserve execution output with
the actual environment and revision when investigating a failure.
