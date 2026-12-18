
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR / "dataset/processed/source_comparison_2023.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "dataset/processed/source_agreement_features.csv"
)

df = pd.read_csv(INPUT_FILE)

# Keep only states available in both sources
df = df[df["_merge"] == "both"].copy()

# Absolute difference
df["Absolute_Difference"] = (
    df["OpenCity_Accidents"] - df["NCRB_Accidents"]
).abs()

# Relative difference using the larger count
denominator = df[
    ["OpenCity_Accidents", "NCRB_Accidents"]
].max(axis=1)

df["Relative_Difference"] = (
    df["Absolute_Difference"] / denominator.where(denominator != 0)
)

# Agreement score: 1 means exact agreement, 0 means maximum disagreement
df["Source_Agreement_Score"] = (
    1 - df["Relative_Difference"]
)

# Categorize source agreement
def agreement_category(score):
    if pd.isna(score):
        return "Not Available"
    elif score >= 0.99:
        return "Very High Agreement"
    elif score >= 0.95:
        return "High Agreement"
    elif score >= 0.80:
        return "Moderate Agreement"
    else:
        return "Low Agreement"

df["Agreement_Category"] = (
    df["Source_Agreement_Score"].apply(agreement_category)
)

# Save indicators
df.to_csv(OUTPUT_FILE, index=False)

print("SOURCE AGREEMENT FEATURES CREATED")
print("=" * 50)

print("Total matched states:", len(df))

print("\nAgreement categories:")
print(df["Agreement_Category"].value_counts())

print("\nLowest agreement states:")
print(
    df.sort_values("Source_Agreement_Score")[
        ["State", "OpenCity_Accidents",
         "NCRB_Accidents", "Source_Agreement_Score",
         "Agreement_Category"]
    ].head(10).to_string(index=False)
)

print("\nSaved to:", OUTPUT_FILE)
