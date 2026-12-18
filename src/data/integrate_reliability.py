
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "dataset" / "processed"

# Load datasets
features = pd.read_csv(
    DATA_DIR / "state_year_features.csv"
)

agreement = pd.read_csv(
    DATA_DIR / "source_agreement_features.csv"
)

# Select reliability-related columns
agreement = agreement[
    ["State", "Source_Agreement_Score", "Agreement_Category"]
].copy()

# Merge agreement information
df = features.merge(
    agreement,
    on="State",
    how="left"
)

# Agreement is available only for the 2023 comparison
df.loc[
    df["Year"] != 2023,
    ["Source_Agreement_Score", "Agreement_Category"]
] = pd.NA

# Save integrated dataset
output_file = DATA_DIR / "reliability_aware_dataset.csv"
df.to_csv(output_file, index=False)

print("RELIABILITY-AWARE DATASET CREATED")
print("=" * 50)

print("Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nAgreement availability by year:")
print(
    df.groupby("Year")["Source_Agreement_Score"]
    .count()
)

print("\nPreview:")
print(df.head(10).to_string(index=False))

print("\nSaved to:", output_file)
