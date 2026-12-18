
import os
import shutil
import warnings

import numpy as np
import pandas as pd

from autogluon.tabular import TabularPredictor

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_DIR = os.path.join(BASE_DIR, "dataset", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models_saved")
RESULT_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "mitra_autogluon")

# ==========================================
# 2. LOAD DATA
# ==========================================

train_df = pd.read_csv(
    os.path.join(DATA_DIR, "classification_train.csv")
)

val_df = pd.read_csv(
    os.path.join(DATA_DIR, "classification_validation.csv")
)

test_df = pd.read_csv(
    os.path.join(DATA_DIR, "classification_test.csv")
)

print("Dataset shapes:")
print("Train:", train_df.shape)
print("Validation:", val_df.shape)
print("Test:", test_df.shape)

# ==========================================
# 3. TARGET AND LEAKAGE REMOVAL
# ==========================================

TARGET = "Risk_Category"

if TARGET not in train_df.columns:
    raise ValueError("Risk_Category column not found!")

DROP_COLS = [
    TARGET,
    "Risk_Label",
    "Target_Next_Year_Accidents"
]

# Do not use target-derived columns as inputs.
X_train = train_df.drop(columns=DROP_COLS, errors="ignore")
X_val = val_df.drop(columns=DROP_COLS, errors="ignore")
X_test = test_df.drop(columns=DROP_COLS, errors="ignore")

# Ensure identical feature columns and ordering.
X_val = X_val.reindex(columns=X_train.columns)
X_test = X_test.reindex(columns=X_train.columns)

# ==========================================
# 4. PREPARE AUTOG L UON DATA
# ==========================================

# AutoGluon can handle categorical columns.
# Convert object columns consistently.

categorical_cols = X_train.select_dtypes(
    include=["object", "category"]
).columns.tolist()

for col in categorical_cols:
    X_train[col] = X_train[col].fillna("Missing").astype(str)
    X_val[col] = X_val[col].fillna("Missing").astype(str)
    X_test[col] = X_test[col].fillna("Missing").astype(str)

# Convert numeric columns safely.
for col in X_train.columns:
    if col not in categorical_cols:
        X_train[col] = pd.to_numeric(
            X_train[col], errors="coerce"
        )
        X_val[col] = pd.to_numeric(
            X_val[col], errors="coerce"
        )
        X_test[col] = pd.to_numeric(
            X_test[col], errors="coerce"
        )

# Remove columns that contain no training values.
empty_cols = X_train.columns[
    X_train.isna().all()
].tolist()

X_train.drop(columns=empty_cols, inplace=True)
X_val.drop(columns=empty_cols, inplace=True)
X_test.drop(columns=empty_cols, inplace=True)

# Add target to each split.
train_data = X_train.copy()
val_data = X_val.copy()

train_data[TARGET] = train_df[TARGET].astype(str).values
val_data[TARGET] = val_df[TARGET].astype(str).values

y_test = test_df[TARGET].astype(str).values

print("\nFeatures used:", X_train.columns.tolist())
print("Classes:", sorted(train_data[TARGET].unique()))

# ==========================================
# 5. INITIALIZE MITRA
# ==========================================

print("\nInitializing Mitra...")

# Remove an earlier saved run if present.
if os.path.exists(MODEL_PATH):
    shutil.rmtree(MODEL_PATH)

predictor = TabularPredictor(
    label=TARGET,
    problem_type="multiclass",
    eval_metric="accuracy",
    path=MODEL_PATH
)

# ==========================================
# 6. TRAIN ONLY MITRA
# ==========================================

print("\nTraining Mitra model...")

predictor.fit(
    train_data=train_data,
    tuning_data=val_data,
    hyperparameters={
        "MITRA": {}
    },
    time_limit=600,
    verbosity=2
)

print("\nMitra training completed!")

# ==========================================
# 7. VALIDATION EVALUATION
# ==========================================

val_predictions = predictor.predict(X_val)

val_accuracy = accuracy_score(
    val_data[TARGET],
    val_predictions
)

val_precision = precision_score(
    val_data[TARGET],
    val_predictions,
    average="macro",
    zero_division=0
)

val_recall = recall_score(
    val_data[TARGET],
    val_predictions,
    average="macro",
    zero_division=0
)

val_f1 = f1_score(
    val_data[TARGET],
    val_predictions,
    average="macro",
    zero_division=0
)

print("\nMITRA VALIDATION RESULTS")
print("------------------------------")
print(f"Accuracy  : {val_accuracy:.4f}")
print(f"Precision : {val_precision:.4f}")
print(f"Recall    : {val_recall:.4f}")
print(f"F1-score  : {val_f1:.4f}")

# ==========================================
# 8. TEST EVALUATION
# ==========================================

print("\nEvaluating on test data...")

test_predictions = predictor.predict(X_test)

accuracy = accuracy_score(
    y_test,
    test_predictions
)

precision = precision_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)

print("\nMITRA FINAL TEST RESULTS")
print("================================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}")

print("\nClassification Report:")

print(classification_report(
    y_test,
    test_predictions,
    labels=["High", "Low", "Medium"],
    zero_division=0
))

print("\nConfusion Matrix:")

print(confusion_matrix(
    y_test,
    test_predictions,
    labels=["High", "Low", "Medium"]
))

# ==========================================
# 9. SAVE METRICS
# ==========================================

metrics_df = pd.DataFrame([{
    "Model": "Mitra",
    "Validation_Accuracy": val_accuracy,
    "Validation_Precision": val_precision,
    "Validation_Recall": val_recall,
    "Validation_F1": val_f1,
    "Test_Accuracy": accuracy,
    "Test_Precision": precision,
    "Test_Recall": recall,
    "Test_F1": f1
}])

metrics_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "mitra_classifier_metrics.csv"
    ),
    index=False
)

# ==========================================
# 10. SAVE PREDICTIONS
# ==========================================

prediction_df = pd.DataFrame({
    "Actual": y_test,
    "Predicted": np.asarray(test_predictions).astype(str)
})

prediction_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "mitra_predictions.csv"
    ),
    index=False
)

# ==========================================
# 11. SAVE FEATURE IMPORTANCE
# ==========================================

try:
    importance = predictor.feature_importance(
        data=val_data,
        feature_stage="original"
    )

    importance.to_csv(
        os.path.join(
            RESULT_DIR,
            "mitra_feature_importance.csv"
        )
    )

    print("\nFeature importance saved.")

except Exception as e:
    print("\nFeature importance unavailable:", e)

# ==========================================
# 12. FINAL SUMMARY
# ==========================================

print("\nSaved files:")
print("Model:", MODEL_PATH)
print("Metrics: results/mitra_classifier_metrics.csv")
print("Predictions: results/mitra_predictions.csv")

print("\nMITRA EXECUTION COMPLETED!")
