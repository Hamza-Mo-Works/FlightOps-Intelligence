# FlightOps architecture

Monthly BTS source files feed Bronze ingestion. Silver applies typing, quality
rules, operational flags and flight-key deduplication. Gold produces daily flight
performance, airport congestion and carrier performance aggregates.

The semantic layer registers domains, metrics, mappings, questions and data
products. Analytical requests resolve approved metadata and aggregate additive
components using SUM or ratio-of-sums expressions.

The project has notebook-based query/context/runtime stages and a direct SQL app
backend. The deployed backend validates analytical tool requests, queries the
warehouse and preserves returned rows for the Streamlit interface. AI proposes
structured requests and narration; Python and SQL compute the analytical values.

The ML branch prepares datasets, historical features, splitting and training.
V1 inference reads persisted BTS/calendar references. V2 adds origin/destination
weather snapshots selected at a predeparture cutoff and restores the release's
feature order and categorical encodings before classifier inference.

Data writes belong to preparation/backfill/training notebooks. The conversational
and prediction application consumes prepared resources. Code tests, table
reconciliation, model evaluation and deployed UI validation cover different
parts of this architecture and should be reported separately.
