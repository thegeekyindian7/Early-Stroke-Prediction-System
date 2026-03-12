import streamlit as st
import numpy as np
import pickle
import pandas as pd
import sys
from pathlib import Path

st.set_page_config(
    page_title="Early Stroke Risk Dashboard",
    layout="wide"
)

st.markdown("""
<style>

.stApp {
    background-color:black;
}

.block-container {
    padding-top:2rem;
    padding-bottom:2rem;
    max-width:1100px;
}

section[data-testid="stSidebar"]{
    background-color:black;
    border-right:1px solid #e5e7eb;
}

.prediction-card{
    background:white;
    padding:28px;
    border-radius:14px;
    border:1px solid #e5e7eb;
    box-shadow:0px 4px 14px rgba(0,0,0,0.08);
    text-align:center;
    max-width:420px;
    margin:auto;
}

</style>
""", unsafe_allow_html=True)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
PREPROCESSOR_PATH = Path("artifacts/preprocessor.pkl")
MODELS_DIR = Path("artifacts/models")

MODEL_NAME_MAP = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "balanced_random_forest": "Balanced Random Forest",
    "xgboost_weighted": "XGBoost (Weighted)",
    "xgboost_smote": "XGBoost (SMOTE)"
}

@st.cache_resource
def load_preprocessor():
    with open(PREPROCESSOR_PATH, "rb") as f:
        return pickle.load(f)
preprocessor = load_preprocessor()

@st.cache_resource
def load_models():
    models = {}
    for model_file in MODELS_DIR.glob("*.pkl"):
        with open(model_file, "rb") as f:
            models[model_file.stem] = pickle.load(f)
    return models

models = load_models()
if not models:
    st.error("No trained models found. Run the training pipeline first.")
    st.stop()
st.title(" Early Stroke Risk Screening Dashboard")
st.caption(
    "Clinical decision support tool powered by ensemble machine learning"
)

st.divider()
st.sidebar.header("Model Selection")
model_names = list(models.keys())
display_names = [MODEL_NAME_MAP.get(m, m) for m in model_names]
selected_display_name = st.sidebar.selectbox(
    "Choose prediction model",
    options=display_names
)

selected_model_name = [
    k for k, v in MODEL_NAME_MAP.items() if v == selected_display_name
][0]

selected_model = models[selected_model_name]
st.subheader("Patient Information")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox(
            "Gender",
            ["Male", "Female", "Other"]
        )

        age = st.number_input(
            "Age",
            0,120,40
        )

        hypertension = st.selectbox(
            "Hypertension",
            ["No","Yes"]
        )

        heart_disease = st.selectbox(
            "Heart Disease",
            ["No","Yes"]
        )

        ever_married = st.selectbox(
            "Ever Married",
            ["Yes","No"]
        )
    with col2:

        work_type = st.selectbox(
            "Work Type",
            ["Private","Self-employed","Govt_job","children","Never_worked"]
        )

        residence_type = st.selectbox(
            "Residence Type",
            ["Urban","Rural"]
        )

        avg_glucose_level = st.number_input(
            "Average Glucose Level",
            50.0,300.0,120.0
        )

        bmi = st.number_input(
            "BMI",
            10.0,60.0,25.0
        )

        smoking_status = st.selectbox(
            "Smoking Status",
            ["Never Smoked","Formerly Smoked","Smokes","Unknown"]
        )
    submit = st.form_submit_button("Predict Stroke Risk")

if submit:
    hypertension = 1 if hypertension=="Yes" else 0
    heart_disease = 1 if heart_disease=="Yes" else 0
    smoking_status_map = {
        "Never Smoked":"never smoked",
        "Formerly Smoked":"formerly smoked",
        "Smokes":"smokes",
        "Unknown":"Unknown"
    }
    smoking_status = smoking_status_map[smoking_status]

    input_df = pd.DataFrame({
        "gender":[gender],
        "age":[age],
        "hypertension":[hypertension],
        "heart_disease":[heart_disease],
        "ever_married":[ever_married],
        "work_type":[work_type],
        "Residence_type":[residence_type],
        "avg_glucose_level":[avg_glucose_level],
        "bmi":[bmi],
        "smoking_status":[smoking_status]
    })
    X_input_processed = preprocessor.transform(input_df)

    prediction = selected_model.predict(X_input_processed)[0]

    if hasattr(selected_model,"predict_proba"):
        probability = float(selected_model.predict_proba(X_input_processed)[0][1])
    else:
        probability = 0

    st.subheader("Prediction Result")
    if prediction == 1:
        risk = "HIGH RISK<br><span style='font-size:14px;font-weight:normal;'>(Recommend medical consultation)</span>"
        color = "#e53935"
    else:
        risk = "LOW RISK"
        color = "#2e7d32"

    st.markdown(
        f"""
        <div class="prediction-card">
        <h3>Stroke Risk Prediction</h3>
        <h2 style="color:{color};">
        {risk}
        </h2>
        <p style="font-size:16px;">
        <b>Probability:</b> {probability*100:.1f}%
        </p>
        <p style="font-size:14px;color:#6b7280;">
        Model: {selected_display_name}
        </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.progress(probability)