
import os
import random
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from tabm import TabM
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. REPRODUCIBILITY
# ==========================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")

# ==========================================
# 2. PROJECT PATHS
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
# 3. LOAD DATA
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
# 4. TARGET AND FEATURE PREPARATION
# ==========================================

TARGET = "Risk_Category"

if TARGET not in train_df.columns:
    raise ValueError(f"{TARGET} not found in training data")

# Remove target and leakage columns.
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

# Align columns.
X_val = X_val.reindex(columns=X_train.columns)
X_test = X_test.reindex(columns=X_train.columns)

# ==========================================
# 5. CATEGORICAL ENCODING
# ==========================================

categorical_cols = X_train.select_dtypes(
    include=["object", "category"]
).columns.tolist()

for col in categorical_cols:

    X_train[col] = X_train[col].fillna("Missing").astype(str)
    X_val[col] = X_val[col].fillna("Missing").astype(str)
    X_test[col] = X_test[col].fillna("Missing").astype(str)

    categories = sorted(X_train[col].unique())

    mapping = {
        value: index
        for index, value in enumerate(categories)
    }

    X_train[col] = X_train[col].map(mapping)
    X_val[col] = X_val[col].map(mapping).fillna(-1)
    X_test[col] = X_test[col].map(mapping).fillna(-1)

# Convert to numeric.
X_train = X_train.apply(pd.to_numeric, errors="coerce")
X_val = X_val.apply(pd.to_numeric, errors="coerce")
X_test = X_test.apply(pd.to_numeric, errors="coerce")

# Remove columns completely missing in training.
empty_cols = X_train.columns[
    X_train.isna().all()
].tolist()

X_train.drop(columns=empty_cols, inplace=True)
X_val.drop(columns=empty_cols, inplace=True)
X_test.drop(columns=empty_cols, inplace=True)

# ==========================================
# 6. IMPUTATION AND SCALING
# ==========================================

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_val = imputer.transform(X_val)
X_test = imputer.transform(X_test)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# ==========================================
# 7. TARGET ENCODING
# ==========================================

label_encoder = LabelEncoder()

y_train = label_encoder.fit_transform(y_train_raw)

y_val = label_encoder.transform(y_val_raw)
y_test = label_encoder.transform(y_test_raw)

NUM_CLASSES = len(label_encoder.classes_)
NUM_FEATURES = X_train.shape[1]

print("\nClasses:", label_encoder.classes_)
print("Features:", NUM_FEATURES)

# ==========================================
# 8. CONVERT TO PYTORCH TENSORS
# ==========================================

X_train_tensor = torch.tensor(
    X_train, dtype=torch.float32
)

X_val_tensor = torch.tensor(
    X_val, dtype=torch.float32
)

X_test_tensor = torch.tensor(
    X_test, dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train, dtype=torch.long
)

y_val_tensor = torch.tensor(
    y_val, dtype=torch.long
)

# ==========================================
# 9. TABM MODEL
# ==========================================

N_ENSEMBLE = 16

model = TabM.make(
    n_num_features=NUM_FEATURES,
    cat_cardinalities=[],
    d_out=NUM_CLASSES,
    k=N_ENSEMBLE
).to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0.0001
)

criterion = nn.CrossEntropyLoss()

# ==========================================
# 10. TRAINING
# ==========================================

EPOCHS = 100
PATIENCE = 15
BATCH_SIZE = 32

best_val_loss = float("inf")
best_state = None
patience_counter = 0

print("\nTraining TabM...")

for epoch in range(EPOCHS):

    model.train()

    indices = torch.randperm(
        len(X_train_tensor)
    )

    total_loss = 0

    for start in range(0, len(indices), BATCH_SIZE):

        batch_indices = indices[
            start:start + BATCH_SIZE
        ]

        xb = X_train_tensor[batch_indices].to(DEVICE)
        yb = y_train_tensor[batch_indices].to(DEVICE)

        optimizer.zero_grad()

        output = model(xb)

        # TabM returns ensemble predictions.
        if output.ndim == 3:
            loss = criterion(
                output.reshape(-1, NUM_CLASSES),
                yb.repeat(output.shape[1])
            )
        else:
            loss = criterion(output, yb)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # Validation.
    model.eval()

    with torch.no_grad():

        val_output = model(X_val_tensor.to(DEVICE))

        if val_output.ndim == 3:
            val_output = val_output.mean(dim=1)

        val_loss = criterion(
            val_output,
            y_val_tensor.to(DEVICE)
        ).item()

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

        patience_counter = 0

    else:
        patience_counter += 1

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Train Loss: {total_loss:.4f} | "
            f"Val Loss: {val_loss:.4f}"
        )

    if patience_counter >= PATIENCE:
        print("Early stopping triggered.")
        break

# Restore best model.
if best_state is not None:
    model.load_state_dict(best_state)

# ==========================================
# 11. VALIDATION PREDICTIONS
# ==========================================

model.eval()

with torch.no_grad():

    val_output = model(X_val_tensor.to(DEVICE))

    if val_output.ndim == 3:
        val_output = val_output.mean(dim=1)

    val_predictions = val_output.argmax(dim=1).numpy()

print("\nVALIDATION ACCURACY:",
      accuracy_score(y_val, val_predictions))

# ==========================================
# 12. TEST EVALUATION
# ==========================================

with torch.no_grad():

    test_output = model(X_test_tensor.to(DEVICE))

    if test_output.ndim == 3:
        test_output = test_output.mean(dim=1)

    test_predictions = test_output.argmax(dim=1).numpy()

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

print("\nTABM FINAL TEST RESULTS")
print("==============================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    target_names=label_encoder.classes_.astype(str),
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

# ==========================================
# 13. SAVE RESULTS
# ==========================================

metrics = pd.DataFrame([{
    "Model": "TabM",
    "Dataset": "Test",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-score": f1
}])

metrics.to_csv(
    os.path.join(RESULT_DIR, "tabm_classifier_metrics.csv"),
    index=False
)

predictions = pd.DataFrame({
    "Actual": label_encoder.inverse_transform(y_test),
    "Predicted": label_encoder.inverse_transform(test_predictions)
})

predictions.to_csv(
    os.path.join(RESULT_DIR, "tabm_predictions.csv"),
    index=False
)

# Save model and preprocessing objects.
joblib.dump({
    "model_state_dict": model.state_dict(),
    "imputer": imputer,
    "scaler": scaler,
    "label_encoder": label_encoder,
    "feature_columns": list(train_df.drop(
        columns=DROP_COLS, errors="ignore"
    ).columns),
    "empty_columns": empty_cols,
    "categorical_columns": categorical_cols
}, os.path.join(MODEL_DIR, "tabm_classifier.pkl"))

print("\nTabM training and evaluation completed!")
