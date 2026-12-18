
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "dataset" / "processed"

df = pd.read_csv(
    DATA_DIR / "graph_aligned_accidents.csv"
)

nodes = pd.read_csv(
    DATA_DIR / "state_graph_nodes.csv"
).sort_values("Node_ID")

states = nodes["State"].tolist()
years = [2020, 2021, 2022, 2023, 2024]

# Build annual accident-count matrix
pivot = df.pivot(
    index="Year",
    columns="State",
    values="Accidents"
).reindex(index=years, columns=states)

raw_counts = pivot.to_numpy(dtype=np.float32)

# Observation mask: 1 = observed, 0 = missing
observation_mask = np.isfinite(raw_counts).astype(np.float32)

# Impute missing values using each year's observed median
imputed_counts = raw_counts.copy()

for i in range(len(years)):
    valid = np.isfinite(imputed_counts[i])

    if not valid.any():
        raise ValueError(f"No accident data available for {years[i]}")

    year_median = np.median(imputed_counts[i, valid])
    imputed_counts[i, ~valid] = year_median

# Log transform to reduce differences in state sizes
log_counts = np.log1p(imputed_counts)

# Fit scaler using only training input years: 2020 and 2021
scaler = StandardScaler()
scaler.fit(log_counts[:2].reshape(-1, 1))

scaled_counts = scaler.transform(
    log_counts.reshape(-1, 1)
).reshape(log_counts.shape)

# Feature 1: scaled accident count
# Feature 2: observation indicator
features = np.stack(
    [scaled_counts, observation_mask],
    axis=-1
).astype(np.float32)

# Two-year input windows and following-year targets
# Training: 2020-2021 -> 2022
# Validation: 2021-2022 -> 2023
# Testing: 2022-2023 -> 2024

X_train = features[0:2]
X_val = features[1:3]
X_test = features[2:4]

y_train = imputed_counts[2]
y_val = imputed_counts[3]
y_test = imputed_counts[4]

# Use existing training thresholds for risk categories
train_df = pd.read_csv(DATA_DIR / "classification_train.csv")
target = "Target_Next_Year_Accidents"

low_threshold = train_df[target].quantile(1 / 3)
high_threshold = train_df[target].quantile(2 / 3)

def make_labels(values):
    return np.digitize(
        values,
        bins=[low_threshold, high_threshold]
    ).astype(np.int64)

train_labels = make_labels(y_train)
val_labels = make_labels(y_val)
test_labels = make_labels(y_test)

# Load adjacency matrix
adjacency = pd.read_csv(
    DATA_DIR / "state_adjacency_matrix.csv",
    index_col=0
).to_numpy(dtype=np.float32)

# Save arrays
np.save(DATA_DIR / "gcn_gru_X_train.npy", X_train)
np.save(DATA_DIR / "gcn_gru_X_val.npy", X_val)
np.save(DATA_DIR / "gcn_gru_X_test.npy", X_test)

np.save(DATA_DIR / "gcn_gru_y_train.npy", train_labels)
np.save(DATA_DIR / "gcn_gru_y_val.npy", val_labels)
np.save(DATA_DIR / "gcn_gru_y_test.npy", test_labels)

np.save(DATA_DIR / "gcn_gru_adjacency.npy", adjacency)

print("GCN-GRU DATA PREPARATION")
print("=" * 50)

print("Number of states:", len(states))
print("Input window shape:", X_train.shape)
print("Training labels:", train_labels.shape)
print("Validation labels:", val_labels.shape)
print("Testing labels:", test_labels.shape)

print("\nRisk thresholds:")
print("Low/Medium:", low_threshold)
print("Medium/High:", high_threshold)

print("\nTraining class distribution:")
print(np.bincount(train_labels, minlength=3))

print("\nValidation class distribution:")
print(np.bincount(val_labels, minlength=3))

print("\nTesting class distribution:")
print(np.bincount(test_labels, minlength=3))

print("\nMissing observations in original data:",
      int((observation_mask == 0).sum()))

print("\nSaved GCN-GRU input arrays successfully!")
