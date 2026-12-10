# Application deployment

The source frontend is under
`databricks_apps/flightops-intelligence_2026_10_25-16_57/Conversational-AI-Frontend/`.
The commit plan copies its named source files into
`databricks_apps/Conversational-AI-Frontend/` in the main project. Keep the nested
repository intact and preserve LICENSE and NOTICE with the copied source.

Inspect `requirements.txt`, `app.yaml` and `manifest.yaml` in that app directory
before deploying. The backend uses FLIGHTOPS_WAREHOUSE_ID. Chat configuration
uses FLIGHTOPS_MODEL_NAME. V1 may use FLIGHTOPS_ML_MODEL_URI; V2 requires
FLIGHTOPS_V2_RELEASE_RUN_ID pointing to the prepared release manifest.

Grant the deployed app identity the required warehouse, table and model-artifact
access. Match the runtime's XGBoost version to the release manifest. Confirm
the SQL session timezone is UTC for V2 weather lookup.

Launch the application using its existing deployment configuration. Check chat
for each domain, display of complete SQL rows, V1/V2 selection, supported dates,
unavailable route handling and missing-weather behavior. Source contract tests
do not replace deployment or browser checks.
