
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "dataset" / "processed"

# Load aligned accident data and adjacency matrix
df = pd.read_csv(DATA_DIR / "graph_aligned_accidents.csv")

adjacency = pd.read_csv(
    DATA_DIR / "state_adjacency_matrix.csv",
    index_col=0
).to_numpy(dtype=np.float32)

# Ensure correct ordering
nodes = pd.read_csv(DATA_DIR / "state_graph_nodes.csv")
nodes = nodes.sort_values("Node_ID")

states = nodes["State"].tolist()
num_nodes = len(states)

assert adjacency.shape == (num_nodes, num_nodes)

# Sort yearly data by graph node order
df = df.sort_values(["Year", "Node_ID"])

years = sorted(df["Year"].unique())

# Verify one record per state-year
if df.duplicated(["State", "Year"]).any():
    raise ValueError("Duplicate state-year records found.")

# Prepare node features for each year
feature_columns = [
    "Accidents",
    "Previous_Year_Accidents",
    "Accident_Change",
    "Accident_Percentage_Change"
]

feature_sequences = []
target_sequences = []

for year in years:

    year_df = (
        df[df["Year"] == year]
        .set_index("State")
        .reindex(states)
    )

    # Missing state-year records remain missing.
    # Do not interpret them as zero accidents.
    features = year_df[feature_columns].to_numpy(
        dtype=np.float32
    )

    targets = year_df["Accidents"].to_numpy(
        dtype=np.float32
    )

    feature_sequences.append(features)
    target_sequences.append(targets)

X = np.stack(feature_sequences)
Y = np.stack(target_sequences)

# Save graph data
np.save(DATA_DIR / "state_feature_sequences.npy", X)
np.save(DATA_DIR / "state_accident_sequences.npy", Y)
np.save(DATA_DIR / "state_adjacency.npy", adjacency)

print("GRAPH SEQUENCE PREPARATION")
print("=" * 50)

print("States:", num_nodes)
print("Years:", years)
print("Adjacency shape:", adjacency.shape)
print("Feature sequence shape:", X.shape)
print("Accident sequence shape:", Y.shape)

print("\nMissing feature values:", np.isnan(X).sum())
print("Missing accident targets:", np.isnan(Y).sum())

print("\nSaved:")
print("state_feature_sequences.npy")
print("state_accident_sequences.npy")
print("state_adjacency.npy")
