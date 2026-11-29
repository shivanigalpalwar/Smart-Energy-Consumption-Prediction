import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import io
import tempfile

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf

# ------------------------------------------------------------
# Smart Energy Consumption Prediction
# Uses the exact X and y definitions in the supplied notebook:
# X = df.drop(columns=['Global_active_power', 'datetime'])
# y = df['Global_active_power']
#
# The notebook's final model (Cell 43 architecture, Cell 59 fit,
# Cell 62 save) is SECP.keras. It is trained on raw X values.
# The notebook creates/dumps a ColumnTransformer, but does not
# apply preprocess.fit_transform(X) before model.fit(X, y).
# Therefore this app intentionally does NOT scale the inputs.
# ------------------------------------------------------------
st.set_page_config(
    page_title="Smart Energy | Consumption Predictor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:#f4f7fb;}
[data-testid="stSidebar"] {background:#101c35;}
[data-testid="stSidebar"] * {color:#edf3ff;}
[data-testid="stSidebar"] [data-testid="stFileUploader"] section {background:#182844;}
.hero {background:linear-gradient(115deg,#101c35,#164b68 62%,#16877f);padding:27px 31px;border-radius:20px;color:white;margin:8px 0 22px;box-shadow:0 12px 30px #132b4518;}
.hero .eyebrow {font-size:11px;letter-spacing:2px;font-weight:800;color:#83e2d4;text-transform:uppercase;}
.hero h1 {font:800 30px Manrope,sans-serif;color:white;margin:8px 0;}
.hero p {color:#dcecf4;margin:0;font-size:15px;}
.section-title {font:800 21px Manrope,sans-serif;color:#172944;margin:20px 0 5px;}
.section-sub {color:#738198;font-size:13px;margin-bottom:14px;}
.panel {background:white;border:1px solid #e6edf5;border-radius:16px;padding:17px 19px;box-shadow:0 5px 18px #18324d08;}
.metric-label {font-size:11px;color:#718096;font-weight:800;letter-spacing:1px;text-transform:uppercase;}
.metric-value {font:800 29px Manrope,sans-serif;color:#172944;margin-top:5px;}
.metric-note {font-size:12px;color:#7d8ba0;margin-top:3px;}
.result {background:linear-gradient(120deg,#e8f7f4,#f2f9fb);border:1px solid #cdebe4;border-radius:18px;padding:22px 24px;}
.result-number {font:800 39px Manrope,sans-serif;color:#116d69;}
.tip {background:white;border:1px solid #e7edf4;border-radius:13px;padding:13px 15px;margin:8px 0;color:#31445c;font-size:14px;}
.tip strong {color:#172944;}
div[data-testid="stForm"] {background:white;border:1px solid #e6edf5;border-radius:16px;padding:18px;}
.stButton>button {border-radius:10px;font-weight:700;}
div[data-testid="stMetric"] {background:white;border:1px solid #e6edf5;border-radius:13px;padding:13px;}


/* Fix input label visibility */
div[data-testid="stForm"] label,
div[data-testid="stForm"] [data-testid="stWidgetLabel"],
div[data-testid="stForm"] [data-testid="stWidgetLabel"] p {
    color: #26364d !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    opacity: 1 !important;
}

/* Fix dataset range captions */
div[data-testid="stForm"] [data-testid="stCaptionContainer"],
div[data-testid="stForm"] [data-testid="stCaptionContainer"] p {
    color: #718096 !important;
    opacity: 1 !important;
}

/* Electrical measurements heading */
div[data-testid="stForm"] h4 {
    color: #172944 !important;
}

</style>
""", unsafe_allow_html=True)

MODEL_FILENAME = "SECP.keras"

FEATURES = [
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]

FEATURE_HELP = {
    "Global_reactive_power": "Reactive power drawn by the household (kW).",
    "Voltage": "Average household voltage (V).",
    "Global_intensity": "Average current intensity (A).",
    "Sub_metering_1": "Kitchen appliance sub-meter reading (Wh).",
    "Sub_metering_2": "Laundry appliance sub-meter reading (Wh).",
    "Sub_metering_3": "Electric water-heater and air-conditioner sub-meter reading (Wh).",
}

@st.cache_resource
def load_model_from_path(path):
    return tf.keras.models.load_model(path, compile=False)

def load_uploaded_model(upload):
    suffix = ".keras"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(upload.getvalue())
        temp_path = tmp.name
    try:
        return tf.keras.models.load_model(temp_path, compile=False)
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass

def make_recommendations(values, prediction):
    """Short, practical suggestions based on predicted power and entered readings."""
    tips = []
    # Dataset median = 0.602 kW; 75th percentile = 1.528 kW.
    if prediction <= 0.602:
        tips.append("Your predicted power use is on the lower side. Keep switching off unused appliances and maintain energy-efficient habits.")
    elif prediction <= 1.528:
        tips.append("Your predicted power use is around the usual range in the dataset. Keep an eye on appliances that remain switched on for long periods.")
    else:
        tips.append("Your predicted power use is on the higher side. Try reducing simultaneous use of high-power appliances and avoid leaving appliances running unnecessarily.")

    submeter_names = {
        "Sub_metering_1": "kitchen appliances",
        "Sub_metering_2": "laundry appliances",
        "Sub_metering_3": "water-heating or air-conditioning equipment",
    }
    largest = max(submeter_names, key=lambda key: values[key])
    if values[largest] > 0:
        tips.append(f"The highest sub-meter reading is for {submeter_names[largest]}. Check the usage of these appliances and use efficient settings where possible.")
    if values["Global_intensity"] >= 10:
        tips.append("Several appliances may be drawing power at the same time. Where practical, stagger the use of high-power appliances.")
    return tips
# Sidebar navigation and model upload
with st.sidebar:
    st.markdown("## ⚡ Smart Energy")
    st.caption("Household electricity prediction")
    st.markdown("---")
    page = st.radio("NAVIGATION", ["Predict Consumption", "Understanding the Inputs"], label_visibility="visible")
    st.markdown("---")
    st.markdown("**YOUR TRAINED ANN MODEL**")
    model_upload = st.file_uploader("Upload SECP.keras", type=["keras"])
    st.caption("Or place SECP.keras in the same folder as app.py.")
    st.markdown("---")
    st.caption("Model output: Global_active_power (kW)")

model = None
try:
    if model_upload is not None:
        model = load_uploaded_model(model_upload)
    elif os.path.exists(MODEL_FILENAME):
        model = load_model_from_path(MODEL_FILENAME)
except Exception as exc:
    st.sidebar.error(f"Could not load the model: {exc}")

st.markdown("""
<div class="hero">
  <div class="eyebrow">⚡ Household energy intelligence</div>
  <h1>Smart Energy Consumption Predictor</h1>
  <p>Enter six electrical measurements and estimate household active power using your trained Artificial Neural Network.</p>
</div>
""", unsafe_allow_html=True)

if page == "Understanding the Inputs":
    st.markdown('<div class="section-title">What do these measurements mean?</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">These are the six input columns used by X in your Jupyter notebook. Date/time and Global_active_power are excluded from X.</div>', unsafe_allow_html=True)
    descriptions = [
        ("Global_reactive_power", "Reactive power", "kW", "Power associated with magnetic/electric fields in equipment such as motors."),
        ("Voltage", "Voltage", "V", "Electrical potential difference supplied to household appliances."),
        ("Global_intensity", "Current intensity", "A", "The average electric current drawn by the household."),
        ("Sub_metering_1", "Kitchen sub-meter", "Wh", "Energy recorded for the kitchen sub-meter."),
        ("Sub_metering_2", "Laundry sub-meter", "Wh", "Energy recorded for the laundry sub-meter."),
        ("Sub_metering_3", "Other appliance sub-meter", "Wh", "Energy recorded mainly for the electric water heater and air conditioner."),
    ]
    for col, name, unit, desc in descriptions:
        st.markdown(f'<div class="tip"><strong>{name} · {unit}</strong><br><code>{col}</code><br>{desc}</div>', unsafe_allow_html=True)
    st.info("The model predicts Global_active_power in kW. It does not predict reactive power.")
    st.markdown('<div class="section-title">Model flow</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="panel" style="text-align:center">
    <b>6 electrical measurements</b><br>↓<br>
    <b>Trained ANN</b><br>
    Dense(32, ReLU) → Dense(16, ReLU) → Dense(8, ReLU) → Dense(4, ReLU) → Dense(1, Linear)<br>↓<br>
    <b>Predicted Global_active_power (kW)</b>
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown('<div class="section-title">Enter electrical measurements</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Enter the electrical readings below to get your predicted power consumption.</div>', unsafe_allow_html=True)

    if model is None:
        st.warning("Your trained model is not loaded. Run the final model-saving cell in your notebook to create SECP.keras, then place it beside app.py or upload it using the sidebar.")
        st.code("model.save('SECP.keras')", language="python")
    else:
        with st.form("energy_prediction_form"):
            st.markdown("#### Electrical measurements")
            left, right = st.columns(2)
            with left:
                reactive = st.number_input("Global Reactive Power (kW)", min_value=0.0, max_value=1.39, value=0.10, step=0.01, format="%.4f")
                st.caption("0–1.39 kW")
                voltage = st.number_input("Voltage (V)", min_value=223.2, max_value=254.15, value=240.0, step=0.1, format="%.2f")
                st.caption(" 223.2–254.15 V")
                intensity = st.number_input("Global Intensity (A)", min_value=0.2, max_value=48.4, value=4.0, step=0.1, format="%.3f")
                st.caption("0.2–48.4 A")
            with right:
                sub1 = st.number_input("Sub-metering 1 – Kitchen (Wh)", min_value=0.0, max_value=88.0, value=0.0, step=0.5, format="%.3f")
                st.caption(" 0–88 Wh")
                sub2 = st.number_input("Sub-metering 2 – Laundry (Wh)", min_value=0.0, max_value=80.0, value=0.0, step=0.5, format="%.3f")
                st.caption("0–80 Wh")
                sub3 = st.number_input("Sub-metering 3 – Water heater / AC (Wh)", min_value=0.0, max_value=31.0, value=0.0, step=0.5, format="%.3f")
                st.caption(" 0–31 Wh")
            submitted = st.form_submit_button("⚡ Predict Active Power", type="primary", use_container_width=True)
        if submitted:
            input_values = {
                "Global_reactive_power": reactive,
                "Voltage": voltage,
                "Global_intensity": intensity,
                "Sub_metering_1": sub1,
                "Sub_metering_2": sub2,
                "Sub_metering_3": sub3,
            }
            input_frame = pd.DataFrame([[input_values[c] for c in FEATURES]], columns=FEATURES, dtype=np.float32)
            try:
                prediction = float(np.asarray(model.predict(input_frame, verbose=0)).reshape(-1)[0])
                st.session_state["energy_prediction"] = {
                    "prediction": prediction,
                    "inputs": input_values,
                }
            except Exception as exc:
                st.error(f"Prediction failed. Please check that SECP.keras is the model saved by this notebook. Details: {exc}")

        result = st.session_state.get("energy_prediction")
        if result:
            prediction = result["prediction"]
            values = result["inputs"]
            st.markdown('<div class="section-title">Prediction result</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="result">
              <div class="metric-label">Predicted Global Active Power</div>
              <div class="result-number">{prediction:,.4f} kW</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown('<div class="section-title">Suggestions</div>', unsafe_allow_html=True)
            for tip in make_recommendations(values, prediction):
                st.markdown(f'<div class="tip">• {tip}</div>', unsafe_allow_html=True)

            if st.button("Clear result"):
                st.session_state.pop("energy_prediction", None)
                st.rerun()

st.markdown("---")
st.caption("Smart Energy Consumption Prediction · ANN Regression · Output: Global_active_power")