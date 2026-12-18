
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models_saved"
RESULT_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

# Load datasets
train_df = pd.read_csv(DATA_DIR / "classification_train.csv")
val_df = pd.read_csv(DATA_DIR / "classification_validation.csv")
test_df = pd.read_csv(DATA_DIR / "classification_test.csv")

features = [
    "Year",
    "Accidents",
    "Previous_Year_Accidents",
    "Accident_Change",
    "Accident_Percentage_Change"
]

target = "Risk_Label"

X_train = train_df[features]
y_train = train_df[target]

X_val = val_df[features]
y_val = val_df[target]

X_test = test_df[features]
y_test = test_df[target]

# MLP with training-only scaling
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", MLPClassifier(
        hidden_layer_sizes=(8, 4),
        activation="relu",
        solver="lbfgs",
        alpha=1.0,
        max_iter=2000,
        random_state=42
    ))
])

# Train
model.fit(X_train, y_train)

# Predictions
val_predictions = model.predict(X_val)
test_predictions = model.predict(X_test)

labels = [0, 1, 2]
class_names = ["Low", "Medium", "High"]


def evaluate(actual, predicted, name):

    accuracy = accuracy_score(actual, predicted)

    precision = precision_score(
        actual, predicted,
        labels=labels,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        actual, predicted,
        labels=labels,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        actual, predicted,
        labels=labels,
        average="macro",
        zero_division=0
    )

    print(f"\n{name} RESULTS")
    print("=" * 45)
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-score  : {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        actual,
        predicted,
        labels=labels,
        target_names=class_names,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(
        actual, predicted, labels=labels
    ))

    return {
        "Model": "MLP",
        "Dataset": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    }


results = [
    evaluate(y_val, val_predictions, "Validation"),
    evaluate(y_test, test_predictions, "Test")
]

# Save results
pd.DataFrame(results).to_csv(
    RESULT_DIR / "mlp_classifier_metrics.csv",
    index=False
)

# Save model
joblib.dump(
    model,
    MODEL_DIR / "mlp_classifier.pkl"
)

print("\nMLP model saved successfully!")
