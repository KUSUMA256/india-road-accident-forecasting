
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from torch.utils.data import TensorDataset, DataLoader

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models_saved"
RESULT_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

torch.manual_seed(42)
np.random.seed(42)

DEVICE = torch.device("cpu")

# Load datasets
train_df = pd.read_csv(DATA_DIR / "classification_train.csv")
val_df = pd.read_csv(DATA_DIR / "classification_validation.csv")
test_df = pd.read_csv(DATA_DIR / "classification_test.csv")

FEATURES = [
    "Year",
    "Accidents",
    "Previous_Year_Accidents",
    "Accident_Change",
    "Accident_Percentage_Change"
]

TARGET = "Risk_Label"

X_train = train_df[FEATURES].to_numpy(dtype=np.float32)
y_train = train_df[TARGET].to_numpy(dtype=np.int64)

X_val = val_df[FEATURES].to_numpy(dtype=np.float32)
y_val = val_df[TARGET].to_numpy(dtype=np.int64)

X_test = test_df[FEATURES].to_numpy(dtype=np.float32)
y_test = test_df[TARGET].to_numpy(dtype=np.int64)

# Scale using training data only
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train).astype(np.float32)
X_val = scaler.transform(X_val).astype(np.float32)
X_test = scaler.transform(X_test).astype(np.float32)

# Convert to tensors
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)

X_val_t = torch.tensor(X_val, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.long)

X_test_t = torch.tensor(X_test, dtype=torch.float32)

train_loader = DataLoader(
    TensorDataset(X_train_t, y_train_t),
    batch_size=8,
    shuffle=True
)


# Tabular Transformer architecture
class TabularTransformer(nn.Module):

    def __init__(self, num_features, num_classes):
        super().__init__()

        self.embedding = nn.Linear(1, 32)

        self.cls_token = nn.Parameter(
            torch.zeros(1, 1, 32)
        )

        self.pos_embedding = nn.Parameter(
            torch.zeros(1, num_features + 1, 32)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=32,
            nhead=4,
            dim_feedforward=64,
            dropout=0.1,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        self.classifier = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(16, num_classes)
        )

    def forward(self, x):

        # Represent each numerical feature as a token
        x = x.unsqueeze(-1)

        x = self.embedding(x)

        batch_size = x.size(0)

        cls_token = self.cls_token.expand(
            batch_size, -1, -1
        )

        x = torch.cat([cls_token, x], dim=1)

        x = x + self.pos_embedding

        x = self.transformer(x)

        cls_output = x[:, 0, :]

        return self.classifier(cls_output)


model = TabularTransformer(
    num_features=len(FEATURES),
    num_classes=3
).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0.01
)

# Training with validation-based early stopping
best_val_loss = float("inf")
best_state = None
patience = 20
wait = 0

for epoch in range(150):

    model.train()
    total_loss = 0.0

    for xb, yb in train_loader:

        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(xb)
        loss = criterion(outputs, yb)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    model.eval()

    with torch.no_grad():
        val_outputs = model(X_val_t)
        val_loss = criterion(val_outputs, y_val_t).item()

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_state = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
        }
        wait = 0
    else:
        wait += 1

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch + 1}/150 | "
            f"Train Loss: {total_loss / len(train_loader):.4f} | "
            f"Validation Loss: {val_loss:.4f}"
        )

    if wait >= patience:
        print(f"Early stopping at epoch {epoch + 1}")
        break

# Restore best validation weights
if best_state is not None:
    model.load_state_dict(best_state)

# Evaluation
model.eval()

with torch.no_grad():
    val_predictions = model(X_val_t).argmax(dim=1).numpy()
    test_predictions = model(X_test_t).argmax(dim=1).numpy()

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
        "Model": "Tabular Transformer",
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

# Save metrics
pd.DataFrame(results).to_csv(
    RESULT_DIR / "tabular_transformer_metrics.csv",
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
    RESULT_DIR / "tabular_transformer_predictions.csv",
    index=False
)

# Save model and scaler
torch.save(
    model.state_dict(),
    MODEL_DIR / "tabular_transformer.pth"
)

joblib.dump(
    scaler,
    MODEL_DIR / "tabular_transformer_scaler.pkl"
)

print("\nTabular Transformer saved successfully!")
print("Tabular Transformer training completed!")
