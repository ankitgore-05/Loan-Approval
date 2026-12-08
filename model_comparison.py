import pandas as pd
import streamlit as st
from pathlib import Path

st.title("Model Comparison")
st.write("Comparison of the 5 trained models on the held-out test set (positive class = Approved).")

results = pd.DataFrame([
    {"Model": "Random Forest", "Accuracy": 0.9824, "Precision": 0.9778, "Recall": 0.9944, "F1-score": 0.9860, "ROC-AUC": 0.9973},
    {"Model": "Decision Tree", "Accuracy": 0.9731, "Precision": 0.9739, "Recall": 0.9831, "F1-score": 0.9784, "ROC-AUC": 0.9699},
    {"Model": "SVM", "Accuracy": 0.9450, "Precision": 0.9465, "Recall": 0.9661, "F1-score": 0.9562, "ROC-AUC": 0.9850},
    {"Model": "Logistic Regression", "Accuracy": 0.9227, "Precision": 0.9266, "Recall": 0.9510, "F1-score": 0.9387, "ROC-AUC": 0.9745},
    {"Model": "KNN", "Accuracy": 0.9122, "Precision": 0.9207, "Recall": 0.9397, "F1-score": 0.9301, "ROC-AUC": 0.9657},
])

st.subheader("Accuracy comparison")
acc_df = results.set_index("Model")[["Accuracy"]].sort_values("Accuracy", ascending=True)
st.bar_chart(acc_df)

st.subheader("All metrics comparison")
metrics_df = results.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]]
st.bar_chart(metrics_df)

st.subheader("Metrics table")
st.dataframe(results, hide_index=True, use_container_width=True)

st.caption("Selected model: Random Forest (best cross-validated F1/ROC-AUC and strong test performance).")

graphs_dir = Path(__file__).resolve().parent / "graphs"
comparison_img = graphs_dir / "model_comparison.png"
roc_img = graphs_dir / "roc_curves.png"
cm_img = graphs_dir / "confusion_matrices.png"

if comparison_img.exists():
    st.subheader("Saved comparison graph")
    st.image(str(comparison_img), caption="Model comparison (Accuracy, Precision, Recall, F1-score)", use_container_width=True)
if roc_img.exists():
    st.subheader("ROC curves")
    st.image(str(roc_img), caption="ROC curves (positive class = Approved)", use_container_width=True)
if cm_img.exists():
    st.subheader("Confusion matrices")
    st.image(str(cm_img), caption="Confusion matrices (test set)", use_container_width=True)
