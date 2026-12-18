
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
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

# Load classification datasets
train_df = pd.read_csv(DATA_DIR / "classification_train.csv")
val_df = pd.read_csv(DATA_DIR / "classification_validation.csv")
test_df = pd.read_csv(DATA_DIR / "classification_test.csv")

# Select input features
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

# Create Random Forest Classifier
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=4,
    min_samples_split=4,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Train model
model.fit(X_train, y_train)

# Generate predictions
val_predictions = model.predict(X_val)
test_predictions = model.predict(X_test)

class_names = ["Low", "Medium", "High"]
class_labels = [0, 1, 2]


def evaluate_model(actual, predicted, dataset_name):

    accuracy = accuracy_score(actual, predicted)

    precision = precision_score(
        actual, predicted,
        labels=class_labels,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        actual, predicted,
        labels=class_labels,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        actual, predicted,
        labels=class_labels,
        average="macro",
        zero_division=0
    )

    cm = confusion_matrix(
        actual,
        predicted,
        labels=class_labels
    )

    print(f"\n{dataset_name} RESULTS")
    print("=" * 50)

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-score  : {f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            actual,
            predicted,
            labels=class_labels,
            target_names=class_names,
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(pd.DataFrame(
        cm,
        index=[f"Actual {c}" for c in class_names],
        columns=[f"Predicted {c}" for c in class_names]
    ))

    return {
        "Dataset": dataset_name,
        "Accuracy": accuracy,
        "Precision_Macro": precision,
        "Recall_Macro": recall,
        "F1_Macro": f1
    }


# Evaluate validation and test sets
results = []

results.append(
    evaluate_model(y_val, val_predictions, "Validation")
)

results.append(
    evaluate_model(y_test, test_predictions, "Test")
)

# Save metrics
pd.DataFrame(results).to_csv(
    RESULT_DIR / "random_forest_classifier_metrics.csv",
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
    RESULT_DIR / "random_forest_classifier_predictions.csv",
    index=False
)

# Save trained model
joblib.dump(
    model,
    MODEL_DIR / "random_forest_classifier.pkl"
)

print("\nModel saved successfully!")
print("\nRandom Forest classification completed!")
