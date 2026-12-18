

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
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

torch.manual_seed(42)
np.random.seed(42)

DEVICE = torch.device("cpu")

# Load prepared graph sequences
X_train = np.load(DATA_DIR / "gcn_gru_X_train.npy")
X_val = np.load(DATA_DIR / "gcn_gru_X_val.npy")
X_test = np.load(DATA_DIR / "gcn_gru_X_test.npy")

y_train = np.load(DATA_DIR / "gcn_gru_y_train.npy")
y_val = np.load(DATA_DIR / "gcn_gru_y_val.npy")
y_test = np.load(DATA_DIR / "gcn_gru_y_test.npy")

adjacency = np.load(
    DATA_DIR / "gcn_gru_adjacency.npy"
)

# Convert adjacency to normalized adjacency with self-loops
A = torch.tensor(adjacency, dtype=torch.float32)

num_nodes = A.shape[0]

A = A + torch.eye(num_nodes)

degree = A.sum(dim=1)

degree_inv_sqrt = torch.pow(degree, -0.5)

D = torch.diag(degree_inv_sqrt)

A_normalized = D @ A @ D

A_normalized = A_normalized.to(DEVICE)


# Convert inputs to tensors
X_train = torch.tensor(
    X_train, dtype=torch.float32
).unsqueeze(0).to(DEVICE)

X_val = torch.tensor(
    X_val, dtype=torch.float32
).unsqueeze(0).to(DEVICE)

X_test = torch.tensor(
    X_test, dtype=torch.float32
).unsqueeze(0).to(DEVICE)

y_train = torch.tensor(
    y_train, dtype=torch.long
).to(DEVICE)

y_val = torch.tensor(
    y_val, dtype=torch.long
).to(DEVICE)

y_test = torch.tensor(
    y_test, dtype=torch.long
).to(DEVICE)


# Graph Convolution layer
class GraphConvolution(nn.Module):

    def __init__(self, input_dim, output_dim):
        super().__init__()

        self.linear = nn.Linear(
            input_dim, output_dim
        )

    def forward(self, x, adjacency):

        # x: batch, time, nodes, features
        x = torch.matmul(adjacency, x)

        return self.linear(x)


# GCN-GRU architecture
class GCNGRU(nn.Module):

    def __init__(
        self,
        input_dim=2,
        hidden_dim=16,
        num_classes=3
    ):
        super().__init__()

        self.gcn1 = GraphConvolution(
            input_dim, hidden_dim
        )

        self.gcn2 = GraphConvolution(
            hidden_dim, hidden_dim
        )

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, num_classes)
        )

    def forward(self, x, adjacency):

        # First graph convolution
        x = self.gcn1(x, adjacency)
        x = self.relu(x)
        x = self.dropout(x)

        # Second graph convolution
        x = self.gcn2(x, adjacency)
        x = self.relu(x)

        batch, time, nodes, hidden = x.shape

        # Prepare individual node sequences for GRU
        x = x.permute(0, 2, 1, 3)

        x = x.reshape(
            batch * nodes,
            time,
            hidden
        )

        # Temporal learning
        gru_output, _ = self.gru(x)

        # Last time step
        last_output = gru_output[:, -1, :]

        # Classification
        logits = self.classifier(last_output)

        return logits.reshape(
            batch, nodes, -1
        )


# Initialize model
model = GCNGRU().to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.005,
    weight_decay=0.01
)

# Training with validation early stopping
best_val_loss = float("inf")
best_state = None

patience = 40
wait = 0

for epoch in range(300):

    model.train()

    optimizer.zero_grad()

    train_outputs = model(
        X_train, A_normalized
    )

    train_loss = criterion(
        train_outputs.squeeze(0),
        y_train
    )

    train_loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=1.0
    )

    optimizer.step()

    # Validation
    model.eval()

    with torch.no_grad():

        val_outputs = model(
            X_val, A_normalized
        )

        val_loss = criterion(
            val_outputs.squeeze(0),
            y_val
        ).item()

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_state = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
        }

        wait = 0

    else:
        wait += 1

    if (epoch + 1) % 20 == 0:

        print(
            f"Epoch {epoch + 1}/300 | "
            f"Train Loss: {train_loss.item():.4f} | "
            f"Validation Loss: {val_loss:.4f}"
        )

    if wait >= patience:

        print(
            f"\nEarly stopping at epoch {epoch + 1}"
        )

        break


# Restore best validation model
if best_state is not None:
    model.load_state_dict(best_state)


# Generate predictions
model.eval()

with torch.no_grad():

    val_predictions = model(
        X_val, A_normalized
    ).argmax(dim=-1).squeeze(0).cpu().numpy()

    test_predictions = model(
        X_test, A_normalized
    ).argmax(dim=-1).squeeze(0).cpu().numpy()


# Evaluation
labels = [0, 1, 2]

class_names = [
    "Low",
    "Medium",
    "High"
]


def evaluate(actual, predicted, name):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    accuracy = accuracy_score(
        actual, predicted
    )

    precision = precision_score(
        actual,
        predicted,
        labels=labels,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        actual,
        predicted,
        labels=labels,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        actual,
        predicted,
        labels=labels,
        average="macro",
        zero_division=0
    )

    cm = confusion_matrix(
        actual,
        predicted,
        labels=labels
    )

    print(f"\n{name} RESULTS")
    print("=" * 45)

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-score  : {f1:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            actual,
            predicted,
            labels=labels,
            target_names=class_names,
            zero_division=0
        )
    )

    print("Confusion Matrix:")

    print(
        pd.DataFrame(
            cm,
            index=[
                "Actual Low",
                "Actual Medium",
                "Actual High"
            ],
            columns=[
                "Predicted Low",
                "Predicted Medium",
                "Predicted High"
            ]
        )
    )

    return {
        "Model": "GCN-GRU",
        "Dataset": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    }


results = [
    evaluate(
        y_val.cpu().numpy(),
        val_predictions,
        "Validation"
    ),

    evaluate(
        y_test.cpu().numpy(),
        test_predictions,
        "Test"
    )
]


# Save metrics
pd.DataFrame(results).to_csv(
    RESULT_DIR / "gcn_gru_metrics.csv",
    index=False
)


# Save test predictions
nodes = pd.read_csv(
    DATA_DIR / "state_graph_nodes.csv"
).sort_values("Node_ID")

prediction_df = pd.DataFrame({
    "State": nodes["State"],
    "Actual_Risk_Label": y_test.cpu().numpy(),
    "Predicted_Risk_Label": test_predictions
})

prediction_df["Actual_Risk"] = [
    class_names[int(x)]
    for x in prediction_df["Actual_Risk_Label"]
]

prediction_df["Predicted_Risk"] = [
    class_names[int(x)]
    for x in prediction_df["Predicted_Risk_Label"]
]

prediction_df.to_csv(
    RESULT_DIR / "gcn_gru_test_predictions.csv",
    index=False
)


# Save model
torch.save(
    model.state_dict(),
    MODEL_DIR / "gcn_gru_classifier.pth"
)

print("\nGCN-GRU model saved successfully!")
print("GCN-GRU classification completed!")
