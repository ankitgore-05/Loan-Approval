# Loan Approval Prediction - Viva/Explanation Cheat Sheet

## 1. Project in one line
A machine-learning classification project that predicts whether a loan application will be **Approved** or **Rejected** using applicant financial/profile data.

> Important: This is an educational model prediction, **not** a real bank lending decision.

## 2. Problem & goal
- **Input:** applicant details (income, CIBIL score, loan amount, assets, education, etc.)
- **Output:** `loan_status` = `Approved` or `Rejected`
- **Goal:** train multiple ML models, compare them fairly, and pick the best one.

## 3. Dataset (what we used)
- File: `dataset/loan_approval_dataset.csv`
- Size: **4269 rows, 13 columns**
- Target: `loan_status`
  - Approved: 2656 (62.2%)
  - Rejected: 1613 (37.8%) - *moderately imbalanced*
- Columns:
  - ID (dropped): `loan_id`
  - Numeric features: `no_of_dependents`, `income_annum`, `loan_amount`, `loan_term`, `cibil_score`, `residential_assets_value`, `commercial_assets_value`, `luxury_assets_value`, `bank_asset_value`
  - Categorical features: `education` (Graduate/Not Graduate), `self_employed` (Yes/No)
  - Target: `loan_status` (Approved/Rejected)

## 4. Data quality & cleaning
- Missing values: **none**
- Duplicate rows: **none**
- Issue found: CSV had leading spaces in column names/values (e.g. ` loan_status`, ` Graduate`) -> **stripped**.
- `loan_id` removed because it is just an identifier (not predictive).
- No rows deleted; only formatting cleaned.

## 5. EDA (Exploratory Data Analysis) - what we observed
Graphs saved in `graphs/`.
- **Target distribution:** more Approved than Rejected (imbalance).
- **CIBIL score:** strongest visible separator - higher CIBIL scores mostly map to Approved.
- **Income/loan/assets:** right-skewed; approved vs rejected overlap a lot.
- **Correlation heatmap:** income/loan amount/assets are positively correlated (makes sense financially). Correlation != causation.
- **Categorical (education/self_employed):** both classes appear in both groups; no strong visual separation.

## 6. Preprocessing (very important)
We used a **scikit-learn Pipeline + ColumnTransformer** (prevents data leakage).

| Feature type | Steps |
|---|---|
| Numeric | `SimpleImputer(median)` -> `StandardScaler` |
| Categorical | `SimpleImputer(most_frequent)` -> `OneHotEncoder(handle_unknown="ignore")` |

- **Why imputer if no missing values?** safe/reproducible for future unseen data.
- **Why scaling?** required for distance/margin-based models (KNN, SVM, Logistic Regression).
- **Why pipeline?** preprocessing is fit only on training data, then applied to test/new data - avoids leakage.

## 7. Train/Test split
- 80% train (3415 rows) / 20% test (854 rows)
- `random_state=42` (reproducible)
- `stratify=y` (keeps same Approved/Rejected ratio in train and test)
- Test set was kept untouched for final evaluation.

## 8. Models used (5)
| Model | Simple idea |
|---|---|
| Logistic Regression | Linear model; estimates probability of approval using a sigmoid. |
| Decision Tree | Learns if/else rules (splits) on features. |
| Random Forest | Many decision trees averaged (ensemble) - more stable/accurate. |
| KNN (K-Nearest Neighbors) | Predicts based on the most similar (nearest) past applicants. |
| SVM (RBF kernel) | Finds best boundary/margin between classes; RBF handles non-linear patterns. |

All models used the **same** split and **same** preprocessing pipeline.

## 9. Evaluation metrics (know these)
Positive class = **Approved**.

| Metric | Meaning (simple) |
|---|---|
| Accuracy | Overall % correct. Can mislead when classes are imbalanced. |
| Precision | Of applications predicted Approved, how many were actually Approved. (controls false approvals) |
| Recall | Of actually Approved applications, how many we correctly caught. (controls missed good applicants) |
| F1-score | Balance of Precision and Recall (harmonic mean). |
| ROC-AUC | How well model ranks Approved higher than Rejected across thresholds (1.0 = perfect). |
| Confusion Matrix | Table of TP, FP, TN, FN (actual vs predicted). |

**Why not accuracy alone?** because classes are imbalanced and false approvals vs false rejections have different costs.

## 10. Results (test set, 854 rows)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Random Forest (selected)** | 0.9824 | 0.9778 | 0.9944 | 0.9860 | 0.9973 |
| Decision Tree | 0.9731 | 0.9739 | 0.9831 | 0.9784 | 0.9699 |
| SVM | 0.9450 | 0.9465 | 0.9661 | 0.9562 | 0.9850 |
| Logistic Regression | 0.9227 | 0.9266 | 0.9510 | 0.9387 | 0.9745 |
| KNN | 0.9122 | 0.9207 | 0.9397 | 0.9301 | 0.9657 |

**Selected model:** Random Forest - best cross-validated F1/ROC-AUC and strong test performance.

## 11. Feature importance (Random Forest)
Top drivers (model behavior, not causation):
1. `cibil_score` (~0.81) - dominant
2. `loan_term` (~0.05)
3. `loan_amount` (~0.03)
4. `income_annum` (~0.02)
5. asset values (~0.02 each)
- Education/self_employed contributed very little.

## 12. Sample prediction
A sample applicant (same schema as training features) was passed through the saved pipeline:
- Predicted: **Approved** (probability ~0.975)
- Disclaimer shown in notebook: educational output only.

## 13. Saved model
- Saved complete pipeline (preprocessing + model): `models/best_loan_pipeline.joblib`
- Loaded back and verified with a sample prediction.
- Security note: only load joblib files from trusted sources.

## 14. How to run / demo
```powershell
cd "D:\MCA\ML\ML Project\Loan Approval Prediction"
.\.venv\Scripts\Activate.ps1
code .
```
Open `notebooks/loan_prediction.ipynb`, select `.venv` kernel, click **Run All**.

## 15. Good viva answers (short)
- **Why Random Forest?** Ensemble of trees reduces overfitting vs a single tree and gave best F1/ROC-AUC.
- **Why not just accuracy?** Imbalanced classes; accuracy can hide bad rejection/approval behavior.
- **What is data leakage?** Using test/future info during training. Prevented by fitting preprocessing inside pipeline on training data only.
- **Why stratify?** Keeps class proportions same in train/test.
- **Most important feature?** CIBIL score (by far).
- **Can this be used in real banking?** No - educational demo; real systems need fairness checks, regulation, more data, monitoring.
- **Limitations:** single dataset, no hyperparameter grid-search tuning, no fairness/bias audit, no cost-sensitive threshold tuning, no deployment.

## 16. Project structure
```text
Loan_Approval_Prediction/
  dataset/loan_approval_dataset.csv
  notebooks/loan_prediction.ipynb   (main work)
  graphs/                           (saved plots)
  models/best_loan_pipeline.joblib  (saved best pipeline)
  requirements.txt
  .gitignore
  CHEATSHEET.md
```

## 17. 30-second explanation (memorize)
"We built a loan approval prediction system using a 4269-record dataset. After cleaning and EDA, we found CIBIL score was the strongest indicator. We preprocessed data with a scikit-learn pipeline (imputation, scaling, one-hot encoding) to avoid leakage, split data 80/20 stratified, and compared 5 models: Logistic Regression, Decision Tree, Random Forest, KNN, and SVM. Random Forest performed best (F1 0.986, ROC-AUC 0.997 on the test set), so we saved it as a reusable pipeline and used it for a sample prediction. This is an educational model, not a real lending decision."
