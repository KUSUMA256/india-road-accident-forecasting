
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "dataset" / "processed"

df = pd.read_csv(DATA_DIR / "model_ready_dataset.csv")

# Chronological split based on target year
train_df = df[df["Target_Year"] == 2022].copy()
val_df = df[df["Target_Year"] == 2023].copy()
test_df = df[df["Target_Year"] == 2024].copy()

# Validate split sizes
print("CHRONOLOGICAL DATA SPLIT")
print("=" * 50)

print("Training:", train_df.shape)
print("Validation:", val_df.shape)
print("Testing:", test_df.shape)

print("\nTraining target years:", train_df["Target_Year"].unique())
print("Validation target years:", val_df["Target_Year"].unique())
print("Testing target years:", test_df["Target_Year"].unique())

# Check for overlapping state-year records
assert set(train_df["Target_Year"]).isdisjoint(
    set(val_df["Target_Year"])
)

assert set(train_df["Target_Year"]).isdisjoint(
    set(test_df["Target_Year"])
)

assert set(val_df["Target_Year"]).isdisjoint(
    set(test_df["Target_Year"])
)

# Save splits
train_df.to_csv(DATA_DIR / "train.csv", index=False)
val_df.to_csv(DATA_DIR / "validation.csv", index=False)
test_df.to_csv(DATA_DIR / "test.csv", index=False)

print("\nSaved:")
print("dataset/processed/train.csv")
print("dataset/processed/validation.csv")
print("dataset/processed/test.csv")

print("\nChronological splitting completed successfully!")
