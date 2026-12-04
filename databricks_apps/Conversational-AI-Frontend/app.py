"""FlightOps Intelligence — interactive direct SQL + Unity Gateway chat."""

import os
import time
import streamlit as st
import pandas as pd
from flightops_backend import AnalysisRejected, answer_question, prepare_sql_presentation

st.set_page_config(page_title="FlightOps Intelligence", page_icon="✈️", layout="wide")

DOMAINS = {
    "Executive Operations": {
        "id": "OPS", "metrics": "M001 · M002 · M003 · M004",
        "example": "How many flights were scheduled in 2025?",
    },
    "Airport Operations": {
        "id": "AIRPORT", "metrics": "M005 · M006 · M007 · M008",
        "example": "Which airports had the longest taxi-out times in 2025?",
    },
    "Carrier Performance": {
        "id": "CARRIER", "metrics": "M009 · M010",
        "example": "Compare Delta and American Airlines cancellation rates in 2025.",
    },
}

for key, default in (("messages", []), ("active_domain", "OPS")):
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.title("✈️ FlightOps")
    st.caption("Enterprise Data · Analytics · AI")
    selected_domain = st.selectbox("Business domain", list(DOMAINS.keys()))
    domain = DOMAINS[selected_domain]["id"]
    if st.session_state.active_domain != domain:
        st.session_state.active_domain = domain
        st.session_state.messages = []
    st.divider()
    st.write("**Active domain:**", domain)
    st.write("**Approved metrics:**", DOMAINS[selected_domain]["metrics"])
    st.write("**Reporting period:** Jan–Dec 2025")
    st.caption("Demo domain selection is not authentication or per-user authorization.")
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.caption("GPT OSS 120B · Unity Gateway")
    st.caption("Data: Unity Catalog Gold + Semantic Layer")
    st.caption("Compute: SQL Warehouse (no Job per question)")

st.title("✈️ FlightOps Intelligence")
st.caption("Enterprise Aviation Analytics · Conversational AI · Experimental ML")

analytics_tab, prediction_tab = st.tabs([
    "💬 Conversational Analytics", "🛫 Flight Delay Predictor"
])

with analytics_tab:
    st.subheader(selected_domain)
    st.write("**Example question:**")
    st.code(DOMAINS[selected_domain]["example"], language=None)

    if not os.getenv("FLIGHTOPS_WAREHOUSE_ID") or not os.getenv("FLIGHTOPS_MODEL_NAME"):
        st.error("Direct backend resources are not configured. Check app.yaml and App resources.")
        st.stop()

    if not st.session_state.messages:
        with st.chat_message("assistant"):
            st.markdown(
                f"Welcome to **FlightOps Intelligence**. Your domain is **{selected_domain}**. "
                "Ask me about approved flight-performance metrics for January–December 2025."
            )

    def display_sql_results(tool_result: dict | None, widget_key: str) -> None:
        """Render the authoritative SQL result, not an LLM-transcribed subset."""
        if not tool_result or tool_result.get("status") != "success":
            return
        presentation = prepare_sql_presentation(tool_result)
        data = presentation["rows"]
        if not data:
            return
        df = pd.DataFrame(data)
        st.markdown("**SQL results — complete returned dataset**")
        st.caption(
            f"{len(data)} of {tool_result['result_count']} rows returned by the SQL query "
            f"· Source: validated FlightOps Gold data"
        )
        if presentation["missing_dates"]:
            st.warning("SQL did not return these requested dates: " + ", ".join(presentation["missing_dates"]))
        if presentation["null_value_dates"]:
            st.warning("SQL returned null metric values for: " + ", ".join(presentation["null_value_dates"]))
        if presentation["date_column"] and presentation["metric_columns"]:
            chart_df = df[["Date"] + presentation["metric_columns"]].copy()
            chart_df["Date"] = pd.to_datetime(chart_df["Date"])
            chart_df = chart_df.set_index("Date")
            st.line_chart(chart_df)
        format_columns = {
            col: st.column_config.NumberColumn(col, format="%.0f" if col.endswith("(flights)") else "%.2f")
            for col in presentation["metric_columns"]
        }
        st.dataframe(
            df, use_container_width=True, hide_index=True,
            height=min(40 + len(data) * 35, 600), column_config=format_columns,
        )
        st.download_button(
            "Download full SQL result (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=f"flightops_{tool_result['domain'].lower()}_{tool_result['intent']}.csv",
            mime="text/csv", key=f"download_{widget_key}",
        )


    for index, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                display_sql_results(message.get("tool_result"), f"history_{index}")
            timing = message.get("timings")
            if timing:
                st.caption(
                    f"Total: {timing['total_s']:.2f}s · Model planning: "
                    f"{timing['model_selection_s']:.2f}s · SQL: {timing['sql_s']:.2f}s · "
                    f"Model answer: {timing['model_answer_s']:.2f}s"
                )
            if message.get("tool_count") is not None:
                st.caption(f"Analytical tool calls: {message['tool_count']}")

    question = st.chat_input("Ask FlightOps Intelligence...")
    if question and question.strip():
        question = question.strip()
        history = [
            {"role": m["role"], "content": m["content"][:800]}
            for m in st.session_state.messages[-6:]
            if m["role"] in {"user", "assistant"}
        ]
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Analyzing approved FlightOps data..."):
                try:
                    result = answer_question(question, domain, history)
                    answer = result["answer"]
                    timing = result["timings"]
                    tool_count = result.get("tool_calls_executed", 0)
                    st.markdown(answer)
                    display_sql_results(result.get("tool_result"), f"current_{len(st.session_state.messages)}")
                    st.caption(
                        f"Total: {timing['total_s']:.2f}s · "
                        f"Model planning: {timing['model_selection_s']:.2f}s · "
                        f"SQL: {timing['sql_s']:.2f}s · "
                        f"Model answer: {timing['model_answer_s']:.2f}s"
                    )
                    st.session_state.messages.append({
                        "role": "assistant", "content": answer,
                        "timings": timing, "tool_count": tool_count,
                        "tool_result": result.get("tool_result"),
                    })
                except AnalysisRejected as exc:
                    answer = f"**I cannot complete this request.** {exc}"
                    st.warning(answer)
                    st.session_state.messages.append({"role":"assistant", "content": answer})
                except Exception as exc:
                    # Don't leak credentials / backend stacktraces to app users.
                    st.error(
                        "The request failed. Check your App logs and verify the model and table "
                        f"resource permissions. Error type: {type(exc).__name__}."
                    )

    st.divider()
    st.caption("BTS · January–December 2025 · Validated Gold metrics · Direct Databricks SQL + Unity Gateway")

with prediction_tab:
    from datetime import date, time as clock_time
    from flightops_backend import AIRLINE_NAMES
    from flightops_predictor import (
        PredictionUnavailable,
        available_airlines,
        available_origins,
        available_destinations,
        predict_delay,
    )
    from flightops_v2_predictor import predict_delay_v2

    st.subheader("Flight Arrival Delay Risk")
    selected_model = st.radio(
        "Model version",
        ["V2 Original — BTS + METAR Weather", "V1 Baseline — BTS Only"],
        horizontal=True,
        key="ml_version",
    )
    is_v2 = selected_model.startswith("V2")
    if is_v2:
        st.caption(
            "Original V2 XGBoost (350 trees, LR 0.05), 40 features including historical "
            "origin/destination METAR weather. Experimental retrospective predictions."
        )
        st.info(
            "Weather is drawn from the historical 2025 archive at the simulated "
            "60-minute predeparture cutoff, with an assumed 15-minute reporting delay. "
            "This is NOT a live or forecast weather service."
        )
        if not os.getenv("FLIGHTOPS_V2_RELEASE_RUN_ID"):
            st.warning(
                "V2 requires FLIGHTOPS_V2_RELEASE_RUN_ID in app.yaml. "
                "Prepare the original V2 release manifest before running predictions. "
                "The V1 model remains available in the selector."
            )
    else:
        st.caption(
            "Original V1 XGBoost, 18 features, BTS history only. "
            "Experimental retrospective predictions; model unchanged."
        )

    if not os.getenv("FLIGHTOPS_WAREHOUSE_ID"):
        st.error("Configure FLIGHTOPS_WAREHOUSE_ID and the SQL Warehouse resource first.")
    else:
        @st.cache_data(ttl=3600, show_spinner=False)
        def _airlines(month):
            return available_airlines(month)

        @st.cache_data(ttl=3600, show_spinner=False)
        def _origins(month, airline):
            return available_origins(month, airline)

        @st.cache_data(ttl=3600, show_spinner=False)
        def _destinations(month, airline, origin):
            return available_destinations(month, airline, origin)

        date_col, depart_col, arrive_col = st.columns([2, 1, 1])
        with date_col:
            flight_date = st.date_input(
                "Historical flight date (Nov–Dec 2025)",
                value=date(2025, 11, 15),
                min_value=date(2025, 11, 1),
                max_value=date(2025, 12, 31),
                key="ml_flight_date",
            )
        with depart_col:
            scheduled_departure = st.time_input(
                "Scheduled departure (origin local time)",
                value=clock_time(14, 0), step=60,
                key="ml_departure_time",
            )
        with arrive_col:
            scheduled_arrival = st.time_input(
                "Scheduled arrival (destination local time)",
                value=clock_time(16, 0), step=60,
                key="ml_arrival_time",
            )

        try:
            month = flight_date.month
            airlines = _airlines(month)
            if not airlines:
                st.warning("No airline references found; check existing Phase 14 V1 lookup resources.")
            else:
                airline_col, origin_col, dest_col = st.columns(3)
                with airline_col:
                    airline = st.selectbox(
                        "Airline", airlines,
                        format_func=lambda code: f"{code} · {AIRLINE_NAMES.get(code, code)}",
                        key="ml_airline",
                    )
                origins = _origins(month, airline)
                with origin_col:
                    origin = st.selectbox("Origin airport", origins, key="ml_origin")
                destinations = _destinations(month, airline, origin) if origin else []
                with dest_col:
                    destination = st.selectbox(
                        "Destination airport", destinations, key="ml_destination"
                    )
                st.caption(
                    "Scheduled times are airport-local. Distance and historical BTS features "
                    "are supplied automatically; V2 additionally looks up both airport METAR snapshots."
                )

                if st.button(
                    "Predict arrival delay risk", type="primary",
                    disabled=not (origin and destination) or (
                        is_v2 and not os.getenv("FLIGHTOPS_V2_RELEASE_RUN_ID")
                    ),
                    key="ml_predict_button",
                ):
                    try:
                        with st.spinner("Retrieving features and scoring the flight..."):
                            score_fn = predict_delay_v2 if is_v2 else predict_delay
                            prediction = score_fn(
                                flight_date, airline, origin, destination,
                                scheduled_departure, scheduled_arrival,
                            )
                        st.metric(
                            "Estimated probability of arrival delay ≥15 min",
                            f"{prediction['probability']:.1%}",
                        )
                        if prediction["alert"]:
                            st.warning(
                                "Above the selected experimental warning threshold; "
                                "this is not a dependable operational alert."
                            )
                        else:
                            st.info(
                                "Below the selected threshold; on-time arrival is not guaranteed."
                            )
                        st.caption(
                            f"{prediction['route']} · Distance: "
                            f"{prediction['distance_miles']:,.0f} miles · "
                            f"Threshold: {prediction['threshold']:.4f}"
                        )
                        if is_v2:
                            wx = prediction["weather"]
                            st.caption(
                                "Historical METAR available: "
                                f"origin {wx['origin']['station']}: "
                                f"{'yes' if wx['origin']['available'] else 'no'} · "
                                f"destination {wx['dest']['station']}: "
                                f"{'yes' if wx['dest']['available'] else 'no'} · "
                                f"Prediction cutoff UTC: {prediction['prediction_cutoff_utc']}"
                            )
                            st.caption(
                                "V2 Original Nov–Dec 2025 evaluation: ROC-AUC 0.6995 · "
                                "PR-AUC 0.4410 · Precision 35.91% · Recall 63.96% · "
                                "F1 0.4600. Probabilities not calibrated."
                            )
                        else:
                            st.caption(
                                "V1 Nov–Dec 2025 evaluation: ROC-AUC 0.6345 · "
                                "PR-AUC 0.3341 · Precision 31.52% · Recall 59.91%. "
                                "Probabilities not calibrated."
                            )
                    except PredictionUnavailable as exc:
                        st.warning(str(exc))
                    except Exception as exc:
                        import logging
                        logging.exception("FlightOps delay inference failed")
                        st.error(
                            "Inference failed. Check the Databricks App logs for the exact "
                            f"traceback. Error type: {type(exc).__name__}."
                        )
        except PredictionUnavailable as exc:
            st.warning(str(exc))
        except Exception as exc:
            import logging
            logging.exception("FlightOps predictor lookup failed")
            st.error(
                "Could not load historical airline/route references. "
                f"Error type: {type(exc).__name__}."
            )
