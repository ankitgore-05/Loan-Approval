import streamlit as st

st.set_page_config(page_title="Loan Approval Prediction", layout="centered")

predict_page = st.Page("predict_app.py", title="Loan Prediction")
compare_page = st.Page("model_comparison.py", title="Model Comparison")

pg = st.navigation([predict_page, compare_page])
pg.run()
