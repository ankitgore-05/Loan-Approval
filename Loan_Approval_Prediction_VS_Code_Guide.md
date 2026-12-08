# Loan Approval Prediction Using Machine Learning

## Project Development Guide

**Development environment:** Visual Studio Code (VS Code)\
**Programming language:** Python\
**Dataset:** User-provided CSV file\
**Current scope:** Data analysis, model training, model evaluation,
comparison, and sample prediction\
**Deployment:** Excluded for now. The project may later be adapted for
Streamlit Community Cloud.

------------------------------------------------------------------------

## 1. Project objective

Build a machine-learning system that predicts whether a loan application
is likely to be approved based on applicant and loan-related information
in the supplied dataset.

The project must include:

-   Dataset inspection and data-quality checks
-   Data cleaning and preprocessing
-   Exploratory Data Analysis (EDA) with clear graphs
-   Training and comparison of six classification algorithms
-   Evaluation using classification metrics and visualizations
-   Feature-importance or model-interpretation analysis where supported
-   A sample prediction for a new applicant
-   Saving the best complete preprocessing-and-model pipeline with
    Joblib

**Important:** A prediction is an educational model output, not a real
lending decision. Do not describe it as a guarantee of loan approval.

------------------------------------------------------------------------

## 2. Algorithms to implement

Train and compare these six algorithms:

1.  Logistic Regression
2.  Decision Tree Classifier
3.  Random Forest Classifier
4.  K-Nearest Neighbors (KNN)
5.  Support Vector Machine (SVM)
6.  Gradient Boosting Classifier

Use the same train/test split and consistent preprocessing so the
comparison is fair. Use a `Pipeline` and `ColumnTransformer` where
appropriate to prevent data leakage.

------------------------------------------------------------------------

## 3. Recommended project folder structure

Create this structure in VS Code. Replace `loan_dataset.csv` with the
actual name of your downloaded file.

``` text
Loan_Approval_Prediction/
│
├── dataset/
│   └── loan_dataset.csv
│
├── notebooks/
│   └── loan_prediction.ipynb
│
├── graphs/
│   ├── target_distribution.png
│   ├── numerical_distributions.png
│   ├── categorical_distributions.png
│   ├── correlation_heatmap.png
│   ├── confusion_matrices.png
│   ├── model_comparison.png
│   └── roc_curves.png
│
├── models/
│   └── best_loan_pipeline.joblib
│
├── src/
│   ├── __init__.py
│   └── (optional Python modules created during development)
│
├── requirements.txt
├── README.md
└── .gitignore
```

You may keep the main work in one Jupyter notebook
(`loan_prediction.ipynb`) opened inside VS Code. The `src/` folder is
optional and can be used later if you split the code into modules.

------------------------------------------------------------------------

## 4. VS Code environment setup

### Install

-   Python 3.10 or newer
-   Visual Studio Code
-   VS Code **Python** extension by Microsoft
-   VS Code **Jupyter** extension by Microsoft

### Open the project

1.  Create a folder named `Loan_Approval_Prediction`.
2.  Open that folder in VS Code.
3.  Put the downloaded CSV file inside `dataset/`.
4.  Create and open a notebook named `notebooks/loan_prediction.ipynb`.
5.  Select the Python environment/kernel created for this project.

### Create a virtual environment

Open the VS Code terminal in the project root.

**Windows PowerShell:**

``` powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can use the environment's Python
executable directly or follow your organization's Windows policy rather
than changing system-wide security settings.

### Install packages

Create `requirements.txt` with:

``` text
pandas
numpy
matplotlib
seaborn
scikit-learn
jupyter
ipykernel
joblib
```

Then run:

``` powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check that the notebook is using the same `.venv` environment.

------------------------------------------------------------------------

## 5. Notebook implementation plan

Work through the following sections in order. Add a Markdown heading in
the notebook for each section, followed by the code cells and a short
interpretation of the output.

### Section 1 --- Project introduction

Explain the problem, objective, dataset source (if known), target
variable, and the planned workflow.

### Section 2 --- Import libraries

Import:

-   `pandas` and `numpy`
-   `matplotlib.pyplot` and `seaborn`
-   Scikit-learn preprocessing, model, splitting, and evaluation tools
-   `joblib`
-   Python utilities such as `pathlib`

Set a consistent plotting style and a random seed for reproducibility.

### Section 3 --- Load the dataset

-   Read the CSV from the `dataset/` folder using a relative path.
-   Display the first five and last five rows.
-   Display the number of rows and columns.
-   Print column names and data types.
-   Inspect the target column and its unique values.

Do not assume the target column is named `Loan_Status` or that it uses
`Y/N`, `Yes/No`, or `0/1`. Inspect the actual CSV first and configure
the target column based on the file.

Example starting point:

``` python
from pathlib import Path
import pandas as pd

DATA_PATH = Path("dataset") / "loan_dataset.csv"
df = pd.read_csv(DATA_PATH)

display(df.head())
print("Shape:", df.shape)
print(df.info())
print(df.isnull().sum())
```

Change the filename to match your actual dataset.

### Section 4 --- Data quality inspection

Check:

-   Missing values per column and percentage
-   Duplicate rows
-   Data types
-   Unique values in categorical columns
-   Numeric summary statistics
-   Unexpected values and inconsistent category labels
-   Whether an identifier column should be excluded from model training

Do not delete rows or columns automatically. Explain and justify each
cleaning decision.

### Section 5 --- Exploratory Data Analysis (EDA)

Create and save useful graphs in the `graphs/` folder. Include a title,
axis labels, readable tick labels, and an appropriate figure size.

Recommended visualizations:

1.  **Target distribution:** Count plot showing approved and rejected
    applications.
2.  **Numerical distributions:** Histograms and/or boxplots for
    numerical features.
3.  **Categorical distributions:** Count plots for selected categorical
    features.
4.  **Target vs categorical features:** Stacked/count plots to examine
    approval patterns.
5.  **Numerical feature relationships:** Boxplots or violin plots
    grouped by the target.
6.  **Correlation heatmap:** Correlations among numerical features only,
    with a clear note that correlation does not imply causation.
7.  **Pair plot:** Optional; use only a manageable subset of columns to
    avoid clutter.

For each graph, write 1--3 sentences describing the main pattern. Do not
claim a relationship is significant merely because it looks visible in a
plot.

### Section 6 --- Prepare features and target

-   Identify the target column from the dataset.
-   Separate `X` (features) and `y` (target).
-   Remove identifiers or leakage columns when justified.
-   Check target labels and class balance.
-   Decide how to handle missing values.
-   Separate numerical and categorical feature columns.

Do not include the target itself, post-decision information, or
information that would not be available at application time in the
feature set.

### Section 7 --- Train/test split

Use a reproducible split, typically:

-   80% training data
-   20% test data
-   `random_state=42`
-   `stratify=y` for classification when class counts allow it

Keep the test set untouched until final evaluation. If tuning models,
use cross-validation on the training data rather than repeatedly
selecting models based on test-set results.

### Section 8 --- Preprocessing pipeline

Build preprocessing with Scikit-learn:

**Numerical columns** - Impute missing values, typically with the
median. - Scale features for Logistic Regression, KNN, and SVM.

**Categorical columns** - Impute missing values, typically with the most
frequent category. - Apply `OneHotEncoder(handle_unknown="ignore")`.

Use `ColumnTransformer` to apply the appropriate transformations to each
column group, and combine it with each estimator in a `Pipeline`.

Scaling is important for Logistic Regression, KNN, and SVM. A single
robust pipeline structure can also be used for tree-based models for
consistency, although scaling is generally not required by those models.

Fit preprocessing only on the training data by keeping it inside the
pipeline. This prevents preprocessing leakage.

### Section 9 --- Train six machine-learning models

Train the following estimators using the same training data and
preprocessing design:

  Model                    Scikit-learn estimator
  ------------------------ ------------------------------
  Logistic Regression      `LogisticRegression`
  Decision Tree            `DecisionTreeClassifier`
  Random Forest            `RandomForestClassifier`
  K-Nearest Neighbors      `KNeighborsClassifier`
  Support Vector Machine   `SVC`
  Gradient Boosting        `GradientBoostingClassifier`

Use reproducible settings where supported. Start with sensible baseline
parameters before attempting tuning. If the dataset is small or
imbalanced, consider class balance and the limitations of the available
sample size.

### Section 10 --- Model evaluation

Evaluate each fitted model on the held-out test set.

Calculate and report:

-   Accuracy
-   Precision
-   Recall
-   F1-score
-   ROC-AUC, when valid probability or score outputs and both test
    classes are available
-   Confusion matrix

For a binary classification problem, specify which class is treated as
the positive class. If the target has more than two classes, adapt the
averaging method and ROC-AUC approach appropriately.

Do not rely on accuracy alone, especially if the target classes are
imbalanced.

### Section 11 --- Evaluation graphs

Create and save:

1.  Confusion matrix heatmap for each model.
2.  Bar chart comparing Accuracy, Precision, Recall, and F1-score.
3.  ROC curves on one chart for models that provide valid scores, for a
    binary task.
4.  Optional Precision--Recall curves, especially if the positive class
    is rare.

Make graph labels and legends clear. State the test-set size and
positive-class definition in the notebook.

### Section 12 --- Model comparison and selection

Create a comparison DataFrame with one row per model and columns for the
evaluation metrics.

Choose a model based on the project objective and the trade-off between
false approvals and false rejections. Do not automatically choose the
model with the highest accuracy. Explain the reason for the final
selection.

If comparing tuned models, use cross-validation on training data. Report
final test-set results only after the selection process is complete.

### Section 13 --- Feature importance / interpretation

Use an interpretation method suitable for the selected model:

-   Tree-based models: inspect `feature_importances_`.
-   Logistic Regression: inspect coefficients with care, considering
    preprocessing and encoded features.
-   Other models: consider permutation importance on held-out data.

Use transformed feature names where possible. Explain that feature
importance describes model behaviour and does not establish causation or
fairness.

### Section 14 --- Predict for a new applicant

Create a small example applicant using the exact feature names and
compatible value types expected by the pipeline.

Pass the applicant data through the **complete saved pipeline**. Display
the predicted class and, if supported, a prediction probability.

Do not invent or omit required features. The example must match the
dataset's schema and preprocessing.

### Section 15 --- Save the best pipeline

Save the selected complete pipeline, including preprocessing and
estimator:

``` python
from pathlib import Path
import joblib

Path("models").mkdir(parents=True, exist_ok=True)
joblib.dump(best_pipeline, "models/best_loan_pipeline.joblib")
```

The variable `best_pipeline` should refer to the already fitted pipeline
selected during model comparison. Save the model only after completing
the evaluation and selection process.

Only load Joblib files from trusted sources. A serialized model can
execute code during loading.

### Section 16 --- Final conclusion

Summarize:

-   Dataset size and target classes
-   Main data-quality issues and cleaning decisions
-   Important EDA observations
-   Models tested
-   Evaluation results
-   Selected model and reason
-   Limitations and possible improvements

------------------------------------------------------------------------

## 6. Evaluation guidance

Use the metrics together rather than treating one score as the complete
measure of model quality.

  -----------------------------------------------------------------------
  Metric                              What it measures
  ----------------------------------- -----------------------------------
  Accuracy                            Overall fraction of correct
                                      predictions

  Precision                           Of predicted approvals, the
                                      fraction that were actually
                                      approvals (when approval is the
                                      positive class)

  Recall                              Of actual approvals, the fraction
                                      correctly identified

  F1-score                            Harmonic mean of precision and
                                      recall

  ROC-AUC                             How well scores rank positive cases
                                      above negative cases

  Confusion matrix                    Counts of correct and incorrect
                                      predictions by class
  -----------------------------------------------------------------------

Clearly document the positive class. In a loan application setting,
false approvals and false rejections can have different consequences, so
explain the chosen evaluation priorities.

------------------------------------------------------------------------

## 7. Coding and quality requirements

-   Write clean, readable Python with meaningful variable names.
-   Use relative paths rather than machine-specific absolute paths.
-   Add comments for important steps, not every line.
-   Use functions for repeated tasks such as plotting or evaluation when
    helpful.
-   Set random seeds where supported.
-   Save graphs with descriptive filenames.
-   Keep the test set separate from training and model selection.
-   Avoid data leakage by fitting preprocessing only on training data.
-   Check for class imbalance before interpreting metrics.
-   Do not fabricate results; report only values produced by the code.
-   Keep the notebook outputs and explanations organized.

------------------------------------------------------------------------

## 8. Current scope boundary

**Do now:** - Python development in VS Code - Dataset inspection and
cleaning - EDA graphs - Six classification algorithms - Model evaluation
and comparison - Feature interpretation - Sample applicant prediction -
Joblib model export

**Do not do yet:** - Build a Streamlit interface - Create `app.py` -
Deploy to Streamlit Community Cloud - Configure hosting or deployment
secrets

Deployment can be planned as a separate later phase after the
machine-learning work is complete.

------------------------------------------------------------------------

## 9. First task --- begin here

1.  Open the project folder in VS Code.
2.  Create and activate the `.venv` environment.
3.  Install the packages from `requirements.txt`.
4.  Place the downloaded CSV file in `dataset/`.
5.  Create `notebooks/loan_prediction.ipynb`.
6.  Start with **Section 1: Project introduction**, then **Section 2:
    Import libraries**, and **Section 3: Load the dataset**.
7.  Before writing preprocessing or model code, inspect the real column
    names, data types, missing values, and target labels.

**Do not assume the dataset schema.** The actual CSV determines the
target column, feature columns, cleaning rules, and sample applicant
fields.
