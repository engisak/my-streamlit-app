import streamlit as st
import streamlit.components.v1 as components
import joblib
import numpy as np

st.set_page_config(
    page_title="AI-MEMS Somalia",
    layout="wide"
)

# ---------------------------------------------------
# Load Models
# ---------------------------------------------------
cdr_model = joblib.load("model/cdr_model.pkl")
u5dr_model = joblib.load("model/u5dr_model.pkl")
encoder = joblib.load("model/district_encoder.pkl")


# ---------------------------------------------------
# Risk Classification
# ---------------------------------------------------
def classify_risk(cdr):

    if cdr < 0.5:
        return "Low"
    elif cdr < 1:
        return "Medium"
    else:
        return "High"


# ---------------------------------------------------
# Estimate Excess Deaths
# ---------------------------------------------------
def estimate_excess_deaths(cdr, population=200000):

    baseline = 0.3  # baseline mortality
    excess_rate = max(cdr - baseline, 0)

    excess_deaths = excess_rate * population / 10000 * 30

    return int(excess_deaths)


# ---------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------
st.sidebar.title("AI-MEMS Prediction Controls")

district = st.sidebar.selectbox(
    "District",
    encoder.classes_
)

month = st.sidebar.slider("Month", 1, 12)
year = st.sidebar.number_input("Year", 2020, 2035, 2025)
households = st.sidebar.number_input("Surveyed Households", 10, 200, 80)

run_prediction = st.sidebar.button("Run Mortality Prediction")


# ---------------------------------------------------
# Default Values
# ---------------------------------------------------
predicted_cdr = 0
predicted_u5dr = 0
risk_level = "Low"
excess_deaths = 0


# ---------------------------------------------------
# Run Prediction
# ---------------------------------------------------
if run_prediction:

    district_encoded = encoder.transform([district])[0]

    features = [[district_encoded, month, year, households]]

    predicted_cdr = float(cdr_model.predict(features)[0])

    predicted_u5dr = float(u5dr_model.predict(features)[0])

    risk_level = classify_risk(predicted_cdr)

    excess_deaths = estimate_excess_deaths(predicted_cdr)


# ---------------------------------------------------
# Load HTML Dashboard
# ---------------------------------------------------
with open("dashboard.html", "r", encoding="utf-8") as f:
    html = f.read()


# ---------------------------------------------------
# Replace Hardcoded Values
# ---------------------------------------------------
html = html.replace("{{PREDICTED_CDR}}", str(round(predicted_cdr, 2)))
html = html.replace("{{PREDICTED_U5DR}}", str(round(predicted_u5dr, 2)))
html = html.replace("{{RISK_LEVEL}}", risk_level)
html = html.replace("{{EXCESS_DEATHS}}", f"{excess_deaths:,}")


# ---------------------------------------------------
# Render Dashboard
# ---------------------------------------------------
components.html(html, height=1500, scrolling=True)
