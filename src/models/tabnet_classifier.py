
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from pytorch_tabnet.tab_model import TabNetClassifier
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

X_train = train_df[features].to_numpy(dtype=np.float32)
y_train = train_df[target].to_numpy(dtype=np.int64)

X_val = val_df[features].to_numpy(dtype=np.float32)
y_val = val_df[target].to_numpy(dtype=np.int64)

X_test = test_df[features].to_numpy(dtype=np.float32)
y_test = test_df[target].to_numpy(dtype=np.int64)

# Create TabNet model
model = TabNetClassifier(
    n_d=4,
    n_a=4,
    n_steps=3,
    gamma=1.3,
    lambda_sparse=0.001,
    optimizer_params=dict(lr=0.01),
    seed=42,
    verbose=0
)

# Train using validation data for early stopping
model.fit(
    X_train=X_train,
    y_train=y_train,
    eval_set=[(X_val, y_val)],
    eval_name=["validation"],
    eval_metric=["accuracy"],
    max_epochs=100,
    patience=15,
    batch_size=16,
    virtual_batch_size=8,
    num_workers=0,
    drop_last=False
)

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

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        actual, predicted,
        labels=labels
    ))

    return {
        "Model": "TabNet",
        "Dataset": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    }


# Evaluate validation and test sets
results = [
    evaluate(y_val, val_predictions, "Validation"),
    evaluate(y_test, test_predictions, "Test")
]

# Save metrics
pd.DataFrame(results).to_csv(
    RESULT_DIR / "tabnet_classifier_metrics.csv",
    index=False
)

# Save test predictions
prediction_df = test_df[
    ["State", "Year", "Target_Year", "Risk_Category", "Risk_Label"]
].copy()

prediction_df["Predicted_Risk_Label"] = test_predictions
prediction_df["Predicted_Risk"] = [
    class_names[int(label)] for label in test_predictions
]

prediction_df.to_csv(
    RESULT_DIR / "tabnet_classifier_predictions.csv",
    index=False
)

# Save model
model.save_model(str(MODEL_DIR / "tabnet_classifier"))

print("\nTabNet model saved successfully!")
print("\nTabNet classification completed!")
