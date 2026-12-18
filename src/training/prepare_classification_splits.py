
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "dataset" / "processed"

# Load existing chronological splits
train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

target = "Target_Next_Year_Accidents"

# Calculate thresholds using training data only
low_threshold = train_df[target].quantile(1 / 3)
high_threshold = train_df[target].quantile(2 / 3)

print("ACCIDENT RISK CLASSIFICATION")
print("=" * 55)

print(f"Low/Medium threshold: {low_threshold:.2f}")
print(f"Medium/High threshold: {high_threshold:.2f}")

if low_threshold >= high_threshold:
    raise ValueError("Risk thresholds are not distinct.")

# Assign risk categories using fixed training thresholds
def assign_risk(accidents):
    return pd.cut(
        accidents,
        bins=[
            -np.inf,
            low_threshold,
            high_threshold,
            np.inf
        ],
        labels=["Low", "Medium", "High"],
        include_lowest=True
    )

for df in [train_df, val_df, test_df]:
    df["Risk_Category"] = assign_risk(df[target])
    df["Risk_Label"] = df["Risk_Category"].cat.codes

# Save classification datasets
train_df.to_csv(DATA_DIR / "classification_train.csv", index=False)
val_df.to_csv(DATA_DIR / "classification_validation.csv", index=False)
test_df.to_csv(DATA_DIR / "classification_test.csv", index=False)

# Display class distributions
for name, df in [
    ("TRAINING", train_df),
    ("VALIDATION", val_df),
    ("TEST", test_df)
]:
    print(f"\n{name} CLASS DISTRIBUTION")
    print(df["Risk_Category"].value_counts().sort_index())

print("\nRisk label mapping:")
print("Low = 0")
print("Medium = 1")
print("High = 2")

print("\nSaved classification datasets:")
print("classification_train.csv")
print("classification_validation.csv")
print("classification_test.csv")

print("\nClassification dataset preparation completed!")
