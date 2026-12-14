
import streamlit as st
import pandas as pd
from pathlib import Path

# =====================================
# CONFIGURATION
# =====================================

st.set_page_config(
    page_title="BLDC Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "results" / "live_predictions.csv"

# =====================================
# DASHBOARD HEADER
# =====================================

st.title("⚙️ BLDC Motor Predictive Maintenance")
st.caption("ESP32 + Raspberry Pi 4 + Machine Learning")

st.warning(
    "EXPERIMENTAL SYSTEM: Models were trained using synthetic data. "
    "Predictions are not validated for real motor faults or RUL. "
    "RPM calibration and vibration baseline calibration are pending."
)

# =====================================
# LIVE DASHBOARD
# =====================================

@st.fragment(run_every="3s")
def live_dashboard():

    if not DATA_FILE.exists():
        st.info(
            "Waiting for sensor data. Start realtime_predictor.py."
        )
        return

    try:
        df = pd.read_csv(DATA_FILE)

    except (OSError, pd.errors.EmptyDataError,
            pd.errors.ParserError) as error:
        st.warning(f"Unable to read live data: {error}")
        return

    if df.empty:
        st.info("No sensor records available yet.")
        return

    required = [
        "rpm",
        "motor_temp_C",
        "vibration_active",
        "audio_rms",
        "audio_peak",
        "predicted_fault",
        "predicted_health",
        "predicted_rul_seconds",
        "received_at"
    ]

    missing = set(required) - set(df.columns)

    if missing:
        st.error(f"Missing columns: {sorted(missing)}")
        return

    latest = df.iloc[-1]

    st.caption(
        f"Total records: {len(df)} | "
        f"Latest reading: {latest['received_at']}"
    )

    # =================================
    # SENSOR METRICS
    # =================================

    st.subheader("Live Sensor Monitoring")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Motor RPM",
        f"{float(latest['rpm']):.1f}"
    )

    c2.metric(
        "Motor Temperature",
        f"{float(latest['motor_temp_C']):.2f} °C"
    )

    c3.metric(
        "Vibration",
        "ACTIVE" if int(latest["vibration_active"]) == 1
        else "INACTIVE"
    )

    c4.metric(
        "Audio RMS",
        f"{float(latest['audio_rms']):.2f}"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Audio Peak", f"{latest['audio_peak']}")
    c2.metric("Throttle", f"{latest['throttle_us']} us")
    c3.metric("Humidity", f"{latest['humidity_pct']}%")
    c4.metric("RPM pulses", f"{latest['pulses_1s']}")

    # =================================
    # SENSOR VALIDATION WARNINGS
    # =================================

    recent = df.tail(20)

    if recent["rpm"].fillna(0).eq(0).all():
        st.warning(
            "RPM sensor: No non-zero RPM readings in the "
            "latest 20 records. Check sensor alignment."
        )

    if recent["vibration_active"].fillna(0).eq(1).all():
        st.warning(
            "Vibration sensor: Active in all latest 20 records. "
            "Motor-off baseline needs calibration."
        )

    # =================================
    # MODEL PREDICTIONS
    # =================================

    st.divider()
    st.subheader("Experimental ML Predictions")

    p1, p2, p3 = st.columns(3)

    p1.metric(
        "Predicted Fault",
        str(latest["predicted_fault"]).replace("_", " ").title()
    )

    p2.metric(
        "Predicted Health",
        str(latest["predicted_health"]).title()
    )

    p3.metric(
        "Predicted RUL",
        f"{float(latest['predicted_rul_seconds']):.1f} min"
    )

    st.caption(
        "These are model outputs from synthetic-data-trained models, "
        "not confirmed diagnoses or measured remaining motor life."
    )

    # =================================
    # SENSOR GRAPHS
    # =================================

    st.divider()
    st.subheader("Live Sensor Graphs")

    chart_data = df.tail(120).copy()

    chart_data["received_at"] = pd.to_datetime(
        chart_data["received_at"],
        errors="coerce"
    )

    chart_data = (
        chart_data.dropna(subset=["received_at"])
        .set_index("received_at")
    )

    left, right = st.columns(2)

    with left:
        st.markdown("**Motor RPM**")
        st.line_chart(chart_data[["rpm"]])

        st.markdown("**Motor Temperature**")
        st.line_chart(chart_data[["motor_temp_C"]])

    with right:
        st.markdown("**Audio RMS**")
        st.line_chart(chart_data[["audio_rms"]])

        st.markdown("**Vibration Events**")
        st.line_chart(chart_data[["vibration_events_1s"]])

    # =================================
    # PREDICTION HISTORY
    # =================================

    st.divider()
    st.subheader("Recent Prediction History")

    columns = [
        "received_at",
        "throttle_us",
        "rpm",
        "motor_temp_C",
        "vibration_active",
        "audio_rms",
        "predicted_fault",
        "predicted_health",
        "predicted_rul_seconds"
    ]

    st.dataframe(
        df[columns].tail(15).iloc[::-1],
        use_container_width=True,
        hide_index=True
    )

    # =================================
    # DOWNLOAD DATA
    # =================================

    st.download_button(
        "Download Live Prediction CSV",
        data=df.to_csv(index=False),
        file_name="bldc_live_predictions.csv",
        mime="text/csv"
    )


live_dashboard()

st.divider()

st.caption(
    "BLDC Predictive Maintenance | "
    "Experimental engineering prototype"
)
