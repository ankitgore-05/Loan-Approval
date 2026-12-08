import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent / "models" / "best_loan_pipeline.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

st.title("Loan Approval Prediction")
st.write("Enter applicant details to get a model-based loan approval prediction.")
st.caption("Educational demo only ? not a real lending decision or guarantee.")

with st.form("loan_form"):
    col1, col2 = st.columns(2)
    with col1:
        no_of_dependents = st.number_input("Number of dependents", min_value=0, max_value=10, value=2, step=1)
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self employed", ["No", "Yes"])
        income_annum = st.number_input("Annual income", min_value=0, value=9600000, step=100000)
        loan_amount = st.number_input("Loan amount", min_value=0, value=29900000, step=100000)
        loan_term = st.number_input("Loan term (months)", min_value=1, max_value=480, value=12, step=1)
    with col2:
        cibil_score = st.number_input("CIBIL score", min_value=300, max_value=900, value=778, step=1)
        residential_assets_value = st.number_input("Residential assets value", min_value=0, value=2400000, step=100000)
        commercial_assets_value = st.number_input("Commercial assets value", min_value=0, value=17600000, step=100000)
        luxury_assets_value = st.number_input("Luxury assets value", min_value=0, value=22700000, step=100000)
        bank_asset_value = st.number_input("Bank asset value", min_value=0, value=8000000, step=100000)

    submitted = st.form_submit_button("Predict")

if submitted:
    try:
        model = load_model()
    except Exception as e:
        st.error(f"Could not load model: {e}")
        st.stop()

    input_df = pd.DataFrame([{
        "no_of_dependents": no_of_dependents,
        "education": education,
        "self_employed": self_employed,
        "income_annum": income_annum,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "cibil_score": cibil_score,
        "residential_assets_value": residential_assets_value,
        "commercial_assets_value": commercial_assets_value,
        "luxury_assets_value": luxury_assets_value,
        "bank_asset_value": bank_asset_value,
    }])

    pred = model.predict(input_df)[0]
    if pred == "Approved":
        st.success(f"Prediction: **{pred}**")
    else:
        st.error(f"Prediction: **{pred}**")

    if hasattr(model, "predict_proba"):
        classes = list(model.classes_)
        proba = model.predict_proba(input_df)[0]
        prob_df = pd.DataFrame({"Class": classes, "Probability": proba})
        st.write("Prediction probabilities")
        st.dataframe(prob_df, hide_index=True, use_container_width=True)

    with st.expander("Input summary"):
        st.dataframe(input_df, hide_index=True, use_container_width=True)
