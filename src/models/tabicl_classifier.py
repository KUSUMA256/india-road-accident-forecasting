
import os
import warnings
import joblib
import numpy as np
import pandas as pd

from tabicl import TabICLClassifier

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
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
# 3. TARGET AND FEATURES
# ==========================================

TARGET = "Risk_Category"

if TARGET not in train_df.columns:
    raise ValueError(f"{TARGET} not found")

DROP_COLS = [
    TARGET,
    "Risk_Label",
    "Target_Next_Year_Accidents"
]

X_train = train_df.drop(
    columns=DROP_COLS, errors="ignore"
)

X_val = val_df.drop(
    columns=DROP_COLS, errors="ignore"
)

X_test = test_df.drop(
    columns=DROP_COLS, errors="ignore"
)

y_train_raw = train_df[TARGET]
y_val_raw = val_df[TARGET]
y_test_raw = test_df[TARGET]

# Keep identical feature columns.
X_val = X_val.reindex(columns=X_train.columns)
X_test = X_test.reindex(columns=X_train.columns)

# ==========================================
# 4. CATEGORICAL ENCODING
# ==========================================

categorical_cols = X_train.select_dtypes(
    include=["object", "category"]
).columns.tolist()

for col in categorical_cols:

    X_train[col] = X_train[col].fillna("Missing").astype(str)
    X_val[col] = X_val[col].fillna("Missing").astype(str)
    X_test[col] = X_test[col].fillna("Missing").astype(str)

    mapping = {
        value: index
        for index, value in enumerate(
            sorted(X_train[col].unique())
        )
    }

    X_train[col] = X_train[col].map(mapping)
    X_val[col] = X_val[col].map(mapping).fillna(-1)
    X_test[col] = X_test[col].map(mapping).fillna(-1)

# ==========================================
# 5. NUMERIC CONVERSION AND IMPUTATION
# ==========================================

X_train = X_train.apply(pd.to_numeric, errors="coerce")
X_val = X_val.apply(pd.to_numeric, errors="coerce")
X_test = X_test.apply(pd.to_numeric, errors="coerce")

empty_cols = X_train.columns[
    X_train.isna().all()
].tolist()

X_train.drop(columns=empty_cols, inplace=True)
X_val.drop(columns=empty_cols, inplace=True)
X_test.drop(columns=empty_cols, inplace=True)

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_val = imputer.transform(X_val)
X_test = imputer.transform(X_test)

# ==========================================
# 6. LABEL ENCODING
# ==========================================

label_encoder = LabelEncoder()

y_train = label_encoder.fit_transform(y_train_raw)
y_val = label_encoder.transform(y_val_raw)
y_test = label_encoder.transform(y_test_raw)

print("\nClasses:", label_encoder.classes_)
print("Number of features:", X_train.shape[1])

# ==========================================
# 7. INITIALIZE TABICL
# ==========================================

print("\nInitializing TabICL...")

model = TabICLClassifier()

# ==========================================
# 8. TRAIN / FIT
# ==========================================

print("\nFitting TabICL...")

model.fit(X_train, y_train)

print("TabICL fitting completed!")

# ==========================================
# 9. VALIDATION
# ==========================================

val_predictions = model.predict(X_val)

print("\nVALIDATION RESULTS")
print("------------------------------")

print("Accuracy:",
      accuracy_score(y_val, val_predictions))

print("Macro Precision:",
      precision_score(
          y_val, val_predictions,
          average="macro", zero_division=0
      ))

print("Macro Recall:",
      recall_score(
          y_val, val_predictions,
          average="macro", zero_division=0
      ))

print("Macro F1:",
      f1_score(
          y_val, val_predictions,
          average="macro", zero_division=0
      ))

# ==========================================
# 10. TEST EVALUATION
# ==========================================

test_predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, test_predictions)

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

print("\nTABICL FINAL TEST RESULTS")
print("================================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}")

print("\nClassification Report:")

print(classification_report(
    y_test,
    test_predictions,
    labels=np.arange(len(label_encoder.classes_)),
    target_names=label_encoder.classes_.astype(str),
    zero_division=0
))

print("\nConfusion Matrix:")

print(confusion_matrix(
    y_test,
    test_predictions,
    labels=np.arange(len(label_encoder.classes_))
))

# ==========================================
# 11. SAVE METRICS
# ==========================================

metrics_df = pd.DataFrame([{
    "Model": "TabICL",
    "Dataset": "Test",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-score": f1
}])

metrics_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "tabicl_classifier_metrics.csv"
    ),
    index=False
)

# ==========================================
# 12. SAVE PREDICTIONS
# ==========================================

prediction_df = pd.DataFrame({
    "Actual": label_encoder.inverse_transform(y_test),
    "Predicted": label_encoder.inverse_transform(
        test_predictions
    )
})

prediction_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "tabicl_predictions.csv"
    ),
    index=False
)

# ==========================================
# 13. SAVE MODEL AND PREPROCESSOR
# ==========================================

joblib.dump(
    {
        "model": model,
        "imputer": imputer,
        "label_encoder": label_encoder,
        "feature_columns": list(
            train_df.drop(
                columns=DROP_COLS,
                errors="ignore"
            ).columns
        ),
        "empty_columns": empty_cols
    },
    os.path.join(
        MODEL_DIR,
        "tabicl_classifier.pkl"
    )
)

print("\nFiles saved successfully!")
print("\nTABICL EXECUTION COMPLETED!")
