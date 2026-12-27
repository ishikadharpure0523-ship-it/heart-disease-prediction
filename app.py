
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------------------------
# 1. Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# --------------------------------------------------
# 2. Custom CSS
# --------------------------------------------------

st.markdown("""
<style>
    .main {
        background-color: #f7f9fc;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1100px;
    }

    .hero {
        background: linear-gradient(135deg, #12304a, #236b85);
        padding: 30px;
        border-radius: 16px;
        color: white;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        margin-bottom: 10px;
    }

    .hero p {
        color: #e4eef5;
        font-size: 16px;
    }

    .section-title {
        color: #173b57;
        font-size: 21px;
        font-weight: 600;
        margin-top: 15px;
        margin-bottom: 10px;
    }

    .result-card {
        padding: 22px;
        border-radius: 12px;
        margin-top: 20px;
        text-align: center;
    }

    .high-risk {
        background-color: #fff0f0;
        border: 1px solid #efb5b5;
        color: #9f2525;
    }

    .low-risk {
        background-color: #eaf8ef;
        border: 1px solid #a8d9b7;
        color: #21663b;
    }

    .disclaimer {
        background-color: #fff8e8;
        border-left: 4px solid #e8ad37;
        padding: 14px;
        border-radius: 5px;
        font-size: 14px;
        color: #604c21;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# 3. Load Saved ML Models
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE_DIR / "SVM_heart.pkl")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    expected_columns = joblib.load(BASE_DIR / "columns.pkl")

    return model, scaler, expected_columns


try:
    model, scaler, expected_columns = load_artifacts()
except Exception:
    st.error(
        "Unable to load the model files. "
        "Please check that SVM_heart.pkl, scaler.pkl, "
        "and columns.pkl are available."
    )
    st.stop()

# --------------------------------------------------
# 4. Application Header
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>Heart Disease Prediction</h1>
    <p>
        A Machine Learning project using Support Vector Machine (SVM)
        to explore heart disease risk prediction from health-related data.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    "Enter the following health-related details to generate a "
    "prediction from the trained machine learning model."
)

# --------------------------------------------------
# 5. User Input Form
# --------------------------------------------------

with st.form("heart_prediction_form"):

    st.markdown(
        '<div class="section-title">Personal Information</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age (years)", 18, 100, 40)

    with col2:
        sex = st.selectbox("Sex", ["M", "F"])

    st.markdown(
        '<div class="section-title">Heart and Blood Measurements</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        chest_pain = st.selectbox(
            "Chest Pain Type",
            ["ATA", "NAP", "TA", "ASY"],
            help=(
                "ATA: Atypical Angina, NAP: Non-Anginal Pain, "
                "TA: Typical Angina, ASY: Asymptomatic"
            )
        )

        resting_bp = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            min_value=80,
            max_value=200,
            value=120
        )

        cholesterol = st.number_input(
            "Cholesterol (mg/dL)",
            min_value=100,
            max_value=600,
            value=200
        )

    with col2:
        fasting_bs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dL",
            [0, 1],
            format_func=lambda x: "Yes (1)" if x == 1 else "No (0)"
        )

        resting_ecg = st.selectbox(
            "Resting ECG",
            ["Normal", "ST", "LVH"]
        )

        max_hr = st.slider(
            "Maximum Heart Rate",
            60,
            220,
            150
        )

    st.markdown(
        '<div class="section-title">Exercise and ECG Indicators</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        exercise_angina = st.selectbox(
            "Exercise-Induced Angina",
            ["Y", "N"],
            format_func=lambda x: (
                "Yes" if x == "Y" else "No"
            )
        )

        oldpeak = st.slider(
            "Oldpeak (ST Depression)",
            0.0,
            6.0,
            1.0,
            step=0.1
        )

    with col2:
        st_slope = st.selectbox(
            "ST Slope",
            ["Up", "Flat", "Down"]
        )

    submitted = st.form_submit_button(
        "Predict Heart Disease Risk",
        use_container_width=True
    )

# --------------------------------------------------
# 6. Process Input and Predict
# --------------------------------------------------

if submitted:

    raw_input = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,
        "Sex_" + sex: 1,
        "ChestPainType_" + chest_pain: 1,
        "RestingECG_" + resting_ecg: 1,
        "ExerciseAngina_" + exercise_angina: 1,
        "ST_Slope_" + st_slope: 1
    }

    try:
        # Convert the input into a DataFrame
        input_df = pd.DataFrame([raw_input])

        # Add missing one-hot encoded columns
        for col in expected_columns:
            if col not in input_df.columns:
                input_df[col] = 0

        # Match the training column order
        input_df = input_df[expected_columns]

        # Apply the saved scaler
        scaled_input = scaler.transform(input_df)

        # Generate prediction
        prediction = model.predict(scaled_input)[0]

        st.markdown("---")
        st.subheader("Prediction Result")

        if prediction == 1:
            st.markdown("""
            <div class="result-card high-risk">
                <h2>Higher Risk Indicated</h2>
                <p>
                    The model classified this input into its
                    heart disease positive class.
                </p>
            </div>
            """, unsafe_allow_html=True)

        else:
            st.markdown("""
            <div class="result-card low-risk">
                <h2>Lower Risk Indicated</h2>
                <p>
                    The model classified this input into its
                    heart disease negative class.
                </p>
            </div>
            """, unsafe_allow_html=True)

        st.caption(
            "This result represents the model's classification, "
            "not a confirmed medical risk assessment."
        )

    except Exception as e:
        st.error(
            "Prediction could not be completed. "
            "Please verify the model, scaler, and feature columns."
        )
        st.exception(e)

# --------------------------------------------------
# 7. Medical Disclaimer and Footer
# --------------------------------------------------

st.markdown("---")

st.markdown("""
<div class="disclaimer">
    <strong>Medical Disclaimer:</strong>
    This application is an educational machine learning project.
    It is not a medical device and must not be used to diagnose,
    rule out, or make treatment decisions about heart disease.
    Consult a qualified healthcare professional for medical advice.
</div>
""", unsafe_allow_html=True)

st.markdown(
    "<p style='text-align:center; color:gray; margin-top:25px;'>"
    "Built by Ishika Dharpure | Machine Learning Project"
    "</p>",
    unsafe_allow_html=True
)
