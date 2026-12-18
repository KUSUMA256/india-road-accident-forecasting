
import os
import copy
import random
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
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
# 1. REPRODUCIBILITY
# ==========================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)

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

historical_df = pd.read_csv(
    os.path.join(DATA_DIR, "graph_aligned_accidents.csv")
)

adjacency_df = pd.read_csv(
    os.path.join(DATA_DIR, "state_adjacency_matrix.csv")
)

print("\nDataset shapes:")
print("Train:", train_df.shape)
print("Validation:", val_df.shape)
print("Test:", test_df.shape)
print("Historical:", historical_df.shape)

# ==========================================
# 4. GRAPH CONSTRUCTION
# ==========================================

adjacency_df = adjacency_df.set_index("State")

states = adjacency_df.index.tolist()

A = adjacency_df.loc[states, states].values.astype(np.float32)

# Add self-loops.
A = A + np.eye(len(states), dtype=np.float32)

# Symmetric normalization:
# D^(-1/2) A D^(-1/2)

degree = A.sum(axis=1)

D_inv_sqrt = np.diag(
    1.0 / np.sqrt(np.maximum(degree, 1e-8))
)

A_normalized = D_inv_sqrt @ A @ D_inv_sqrt

A_tensor = torch.tensor(
    A_normalized,
    dtype=torch.float32,
    device=DEVICE
)

NUM_NODES = len(states)

print("\nGraph nodes:", NUM_NODES)
print("Graph connections:", int((A > 0).sum() - NUM_NODES))


# ==========================================
# 5. HISTORICAL FEATURE PREPARATION
# ==========================================

FEATURES = [
    "Accidents",
    "Previous_Year_Accidents",
    "Two_Year_Lag_Accidents",
    "Accident_Change",
    "Accident_Percentage_Change",
    "Source_Agreement_Score"
]

for col in FEATURES:
    if col not in historical_df.columns:
        raise ValueError(
            f"Missing historical feature: {col}"
        )

historical_df["Year"] = pd.to_numeric(
    historical_df["Year"], errors="coerce"
)

historical_df["State"] = historical_df["State"].astype(str)

historical_df = historical_df[
    historical_df["State"].isin(states)
].copy()

historical_df = historical_df.sort_values(
    ["Year", "State"]
)

# ==========================================
# 6. TRAINING-ONLY IMPUTATION AND SCALING
# ==========================================

# Use only data available through the training feature year.
preprocessing_train = historical_df[
    historical_df["Year"] <= 2021
][FEATURES].copy()

# Identify columns that are completely empty
# in the training period.
empty_features = preprocessing_train.columns[
    preprocessing_train.isna().all()
].tolist()

print("\nFeatures removed because they are entirely missing:")
print(empty_features)

# Remove these columns consistently from all years.
FEATURES = [
    col for col in FEATURES
    if col not in empty_features
]

print("\nFeatures retained:")
print(FEATURES)

if len(FEATURES) == 0:
    raise ValueError("No usable historical features found!")

preprocessing_train = preprocessing_train[FEATURES]

# Fit imputer only on training-period data.
imputer = SimpleImputer(strategy="median")

train_imputed = imputer.fit_transform(
    preprocessing_train
)

# Fit scaler only on training-period data.
scaler = StandardScaler()

scaler.fit(train_imputed)

# Transform all historical records using the same fitted objects.
historical_df[FEATURES] = imputer.transform(
    historical_df[FEATURES]
)

historical_df[FEATURES] = scaler.transform(
    historical_df[FEATURES]
)

print("\nHistorical preprocessing completed!")
print("Final feature count:", len(FEATURES))


# ==========================================
# 7. CREATE TEMPORAL GRAPH SEQUENCES
# ==========================================

def build_sequence(target_year):

    years = list(range(2020, target_year + 1))

    sequence = []

    for year in years:

        year_df = historical_df[
            historical_df["Year"] == year
        ].copy()

        year_df = year_df.drop_duplicates(
            subset=["State"],
            keep="last"
        )

        year_df = year_df.set_index("State")

        year_df = year_df.reindex(states)

        # Missing state-year values are represented as zero
        # after training-fitted imputation and scaling.
        values = year_df[FEATURES].fillna(0).values

        sequence.append(values.astype(np.float32))

    sequence = np.stack(sequence, axis=0)

    return torch.tensor(
        sequence,
        dtype=torch.float32,
        device=DEVICE
    )


# Train: features through 2021.
# Validation: features through 2022.
# Test: features through 2023.

X_train = build_sequence(2021)
X_val = build_sequence(2022)
X_test = build_sequence(2023)

print("\nTemporal graph tensors:")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

# ==========================================
# 8. TARGET LABEL PREPARATION
# ==========================================

CLASS_NAMES = ["High", "Low", "Medium"]

LABEL_MAP = {
    "High": 0,
    "Low": 1,
    "Medium": 2
}

def prepare_labels(df):

    labels = np.full(NUM_NODES, -100, dtype=np.int64)

    for _, row in df.iterrows():

        state = row["State"]
        category = str(row["Risk_Category"])

        if state not in states:
            continue

        if category not in LABEL_MAP:
            raise ValueError(
                f"Unknown category: {category}"
            )

        node_id = states.index(state)

        labels[node_id] = LABEL_MAP[category]

    return torch.tensor(
        labels,
        dtype=torch.long,
        device=DEVICE
    )


y_train = prepare_labels(train_df)
y_val = prepare_labels(val_df)
y_test = prepare_labels(test_df)

train_mask = y_train != -100
val_mask = y_val != -100
test_mask = y_test != -100

print("\nLabel counts:")
print("Train:", int(train_mask.sum()))
print("Validation:", int(val_mask.sum()))
print("Test:", int(test_mask.sum()))

# ==========================================
# 9. SPATIAL GRAPH CONVOLUTION
# ==========================================

class GraphConvolution(nn.Module):

    def __init__(self, input_dim, output_dim):

        super().__init__()

        self.linear = nn.Linear(
            input_dim,
            output_dim
        )

    def forward(self, x, adjacency):

        # x: [nodes, features]

        graph_features = torch.matmul(
            adjacency,
            x
        )

        return torch.relu(
            self.linear(graph_features)
        )


# ==========================================
# 10. NEURAL ODE BLOCK
# ==========================================

class ODEFunction(nn.Module):

    def __init__(self, hidden_dim):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh()
        )

    def forward(self, h):

        return self.net(h)


class ODEBlock(nn.Module):

    def __init__(self, hidden_dim, steps=4):

        super().__init__()

        self.func = ODEFunction(hidden_dim)

        self.steps = steps

    def forward(self, h):

        # Fixed-step Euler integration:
        # dh/dt = f(h)

        dt = 1.0 / self.steps

        for _ in range(self.steps):

            h = h + dt * self.func(h)

        return h


# ==========================================
# 11. STGODE-INSPIRED ARCHITECTURE
# ==========================================

class STGODEClassifier(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim,
        num_classes
    ):

        super().__init__()

        self.graph_conv = GraphConvolution(
            input_dim,
            hidden_dim
        )

        self.temporal_gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.ode_block = ODEBlock(
            hidden_dim,
            steps=4
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, x, adjacency):

        # x: [time, nodes, features]

        spatial_outputs = []

        for t in range(x.shape[0]):

            spatial = self.graph_conv(
                x[t],
                adjacency
            )

            spatial_outputs.append(spatial)

        # [nodes, time, hidden]
        temporal_input = torch.stack(
            spatial_outputs,
            dim=1
        )

        gru_output, _ = self.temporal_gru(
            temporal_input
        )

        # Final temporal representation per node.
        h = gru_output[:, -1, :]

        # Continuous-time representation learning.
        h = self.ode_block(h)

        # Three-class risk classification.
        output = self.classifier(h)

        return output


# ==========================================
# 12. MODEL INITIALIZATION
# ==========================================

model = STGODEClassifier(
    input_dim=len(FEATURES),
    hidden_dim=32,
    num_classes=3
).to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.005,
    weight_decay=0.001
)

criterion = nn.CrossEntropyLoss()

print("\nSTGODE-inspired model initialized!")

# ==========================================
# 13. TRAINING
# ==========================================

EPOCHS = 300
PATIENCE = 40

best_val_loss = float("inf")
best_state = None
patience_counter = 0

history = []

for epoch in range(EPOCHS):

    model.train()

    optimizer.zero_grad()

    train_logits = model(
        X_train,
        A_tensor
    )

    train_loss = criterion(
        train_logits[train_mask],
        y_train[train_mask]
    )

    train_loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    optimizer.step()

    # Validation
    model.eval()

    with torch.no_grad():

        val_logits = model(
            X_val,
            A_tensor
        )

        val_loss = criterion(
            val_logits[val_mask],
            y_val[val_mask]
        )

        val_predictions = val_logits.argmax(dim=1)

        val_accuracy = accuracy_score(
            y_val[val_mask].cpu().numpy(),
            val_predictions[val_mask].cpu().numpy()
        )

    history.append({
        "Epoch": epoch + 1,
        "Train_Loss": train_loss.item(),
        "Validation_Loss": val_loss.item(),
        "Validation_Accuracy": val_accuracy
    })

    if val_loss.item() < best_val_loss:

        best_val_loss = val_loss.item()

        best_state = copy.deepcopy(
            model.state_dict()
        )

        patience_counter = 0

    else:

        patience_counter += 1

    if (epoch + 1) % 10 == 0:

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {train_loss.item():.4f} | "
            f"Val Loss: {val_loss.item():.4f} | "
            f"Val Accuracy: {val_accuracy:.4f}"
        )

    if patience_counter >= PATIENCE:

        print("\nEarly stopping triggered!")

        break


if best_state is None:
    raise RuntimeError("Model training failed.")

model.load_state_dict(best_state)

# ==========================================
# 14. FINAL EVALUATION
# ==========================================

def evaluate_model(X, y, mask, split_name):

    model.eval()

    with torch.no_grad():

        logits = model(
            X,
            A_tensor
        )

        predictions = logits.argmax(dim=1)

    actual = y[mask].cpu().numpy()

    predicted = predictions[mask].cpu().numpy()

    accuracy = accuracy_score(actual, predicted)

    precision = precision_score(
        actual,
        predicted,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        actual,
        predicted,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        actual,
        predicted,
        average="macro",
        zero_division=0
    )

    print(f"\n{split_name} RESULTS")
    print("=" * 40)

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-score  : {f1:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            actual,
            predicted,
            labels=[0, 1, 2],
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    print("Confusion Matrix:")

    print(
        confusion_matrix(
            actual,
            predicted,
            labels=[0, 1, 2]
        )
    )

    return {
        "Model": "STGODE-inspired",
        "Split": split_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    }, actual, predicted


val_metrics, _, _ = evaluate_model(
    X_val,
    y_val,
    val_mask,
    "VALIDATION"
)

test_metrics, actual, predicted = evaluate_model(
    X_test,
    y_test,
    test_mask,
    "FINAL TEST"
)

# ==========================================
# 15. SAVE METRICS
# ==========================================

metrics_df = pd.DataFrame([
    val_metrics,
    test_metrics
])

metrics_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "stgode_classifier_metrics.csv"
    ),
    index=False
)

# ==========================================
# 16. SAVE PREDICTIONS
# ==========================================

prediction_df = pd.DataFrame({
    "Actual": [
        CLASS_NAMES[i] for i in actual
    ],
    "Predicted": [
        CLASS_NAMES[i] for i in predicted
    ]
})

prediction_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "stgode_predictions.csv"
    ),
    index=False
)

# ==========================================
# 17. SAVE TRAINING HISTORY
# ==========================================

pd.DataFrame(history).to_csv(
    os.path.join(
        RESULT_DIR,
        "stgode_training_history.csv"
    ),
    index=False
)

# ==========================================
# 18. SAVE MODEL AND PREPROCESSORS
# ==========================================

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "input_features": FEATURES,
        "states": states,
        "class_names": CLASS_NAMES,
        "hidden_dim": 32,
        "ode_steps": 4,
        "adjacency": A_normalized
    },
    os.path.join(
        MODEL_DIR,
        "stgode_classifier.pth"
    )
)

joblib.dump(
    {
        "imputer": imputer,
        "scaler": scaler,
        "features": FEATURES,
        "states": states,
        "class_names": CLASS_NAMES
    },
    os.path.join(
        MODEL_DIR,
        "stgode_preprocessor.pkl"
    )
)

print("\n===================================")
print("STGODE EXECUTION COMPLETED!")
print("===================================")

print("\nSaved files:")
print("1. models_saved/stgode_classifier.pth")
print("2. models_saved/stgode_preprocessor.pkl")
print("3. results/stgode_classifier_metrics.csv")
print("4. results/stgode_predictions.csv")
print("5. results/stgode_training_history.csv")
