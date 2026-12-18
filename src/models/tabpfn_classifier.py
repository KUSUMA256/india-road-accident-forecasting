
import os
import warnings
import joblib
import numpy as np
import pandas as pd

from tabpfn import TabPFNClassifier

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_DIR = os.path.join(BASE_DIR, "dataset", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models_saved")
RESULT_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

TRAIN_PATH = os.path.join(DATA_DIR, "classification_train.csv")
VAL_PATH = os.path.join(DATA_DIR, "classification_validation.csv")
TEST_PATH = os.path.join(DATA_DIR, "classification_test.csv")

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)
test_df = pd.read_csv(TEST_PATH)

print("Dataset shapes:")
print("Train:", train_df.shape)
print("Validation:", val_df.shape)
print("Test:", test_df.shape)

print("\nAvailable columns:")
print(train_df.columns.tolist())

# --------------------------------------------------
# 3. IDENTIFY TARGET COLUMN
# --------------------------------------------------

target_candidates = [
    "Risk_Category",
    "Risk_Level",
    "Risk_Class",
    "Risk_Label",
    "Target_Class",
    "Target",
    "target",
    "Accident_Risk"
]

target_col = next(
    (col for col in target_candidates if col in train_df.columns),
    None
)

# If no common target name is found, detect
# a column containing the three risk labels.
if target_col is None:
    for col in train_df.columns:
        values = set(train_df[col].dropna().astype(str).str.strip())
        if values.issubset({"0", "1", "2", "Low", "Medium", "High"}):
            if len(values) >= 2:
                target_col = col
                break

if target_col is None:
    raise ValueError(
        "Target column not identified. "
        "Check the printed column names and set target_col manually."
    )

print("\nTarget column:", target_col)

# --------------------------------------------------
# 4. PREPARE FEATURES AND TARGET
# --------------------------------------------------

X_train = train_df.drop(columns=[target_col]).copy()
y_train = train_df[target_col].copy()

X_val = val_df.drop(columns=[target_col]).copy()
y_val = val_df[target_col].copy()

X_test = test_df.drop(columns=[target_col]).copy()
y_test = test_df[target_col].copy()

# Remove columns that contain no training information.
empty_cols = X_train.columns[X_train.isna().all()].tolist()

X_train.drop(columns=empty_cols, inplace=True)
X_val.drop(columns=empty_cols, inplace=True)
X_test.drop(columns=empty_cols, inplace=True)

# Keep the same feature columns and order.
X_val = X_val.reindex(columns=X_train.columns)
X_test = X_test.reindex(columns=X_train.columns)

# --------------------------------------------------
# 5. PREPROCESSING
# --------------------------------------------------

numeric_cols = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_cols = [
    col for col in X_train.columns
    if col not in numeric_cols
]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_cols),
    ("categorical", categorical_pipeline, categorical_cols)
])

# --------------------------------------------------
# 6. TABPFN MODEL
# --------------------------------------------------

print("\nInitializing TabPFN model...")

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", TabPFNClassifier())
])

# --------------------------------------------------
# 7. TRAIN MODEL
# --------------------------------------------------

print("\nTraining TabPFN...")

model.fit(X_train, y_train)

print("Training completed!")

# --------------------------------------------------
# 8. VALIDATION
# --------------------------------------------------

val_predictions = model.predict(X_val)

print("\nVALIDATION RESULTS")
print("------------------------------")

print("Accuracy:",
      accuracy_score(y_val, val_predictions))

print("Macro Precision:",
      precision_score(y_val, val_predictions,
                      average="macro", zero_division=0))

print("Macro Recall:",
      recall_score(y_val, val_predictions,
                   average="macro", zero_division=0))

print("Macro F1:",
      f1_score(y_val, val_predictions,
               average="macro", zero_division=0))

# --------------------------------------------------
# 9. FINAL TEST EVALUATION
# --------------------------------------------------

test_predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, test_predictions)

precision = precision_score(
    y_test, test_predictions,
    average="macro", zero_division=0
)

recall = recall_score(
    y_test, test_predictions,
    average="macro", zero_division=0
)

f1 = f1_score(
    y_test, test_predictions,
    average="macro", zero_division=0
)

print("\nTABPFN FINAL TEST RESULTS")
print("================================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

# --------------------------------------------------
# 10. SAVE METRICS 
# --------------------------------------------------

metrics_df = pd.DataFrame([{
    "Model": "TabPFN",
    "Dataset": "Test",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-score": f1
}])

metrics_path = os.path.join(
    RESULT_DIR,
    "tabpfn_classifier_metrics.csv"
)

metrics_df.to_csv(metrics_path, index=False)

# --------------------------------------------------
# 11. SAVE PREDICTIONS
# --------------------------------------------------

prediction_df = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": test_predictions
})

prediction_path = os.path.join(
    RESULT_DIR,
    "tabpfn_predictions.csv"
)

prediction_df.to_csv(prediction_path, index=False)

# --------------------------------------------------
# 12. SAVE MODEL
# --------------------------------------------------

model_path = os.path.join(
    MODEL_DIR,
    "tabpfn_classifier.pkl"
)

joblib.dump(model, model_path)

print("\nFiles saved successfully:")
print(metrics_path)
print(prediction_path)
print(model_path)

print("\nTABPFN MODEL EXECUTION COMPLETED!")
