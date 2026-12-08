import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Loan Approval Prediction", page_icon="🏦", layout="centered")

MODEL_PATH = "models/best_loan_pipeline.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("Loan Approval Prediction")
st.write("Enter applicant details to predict loan approval.")

with st.form("loan_form"):
    col1, col2 = st.columns(2)

    with col1:
        no_of_dependents = st.number_input("Number of dependents", min_value=0, max_value=10, value=1, step=1)
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self employed", ["No", "Yes"])
        income_annum = st.number_input("Annual income", min_value=0, value=5_000_000, step=100_000)
        loan_amount = st.number_input("Loan amount", min_value=0, value=15_000_000, step=100_000)
        loan_term = st.number_input("Loan term (months)", min_value=1, max_value=480, value=12, step=1)

    with col2:
        cibil_score = st.number_input("CIBIL score", min_value=300, max_value=900, value=700, step=1)
        residential_assets_value = st.number_input("Residential assets value", min_value=0, value=5_000_000, step=100_000)
        commercial_assets_value = st.number_input("Commercial assets value", min_value=0, value=2_000_000, step=100_000)
        luxury_assets_value = st.number_input("Luxury assets value", min_value=0, value=5_000_000, step=100_000)
        bank_asset_value = st.number_input("Bank asset value", min_value=0, value=3_000_000, step=100_000)

    submitted = st.form_submit_button("Predict")

if submitted:
    model = load_model()
    input_df = pd.DataFrame(
        [
            {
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
            }
        ]
    )

    prediction = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0]
    classes = list(model.classes_)
    confidence = proba[classes.index(prediction)] * 100

    if str(prediction).strip().lower() == "approved":
        st.success(f"Prediction: Approved ({confidence:.1f}% confidence)")
    else:
        st.error(f"Prediction: Rejected ({confidence:.1f}% confidence)")

    st.caption("Model: RandomForest pipeline (scikit-learn).")
