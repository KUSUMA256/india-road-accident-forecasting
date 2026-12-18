
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR / "dataset/processed/source_comparison_2023.csv"
)

OUTPUT_DIR = BASE_DIR / "dataset/processed"

df = pd.read_csv(INPUT_FILE)

# Calculate absolute percentage difference
df["Percentage_Difference"] = (
    df["Absolute_Difference"]
    / df["NCRB_Accidents"].replace(0, pd.NA)
) * 100

# Classify discrepancies
def classify_difference(value):
    if pd.isna(value):
        return "Not Comparable"
    elif value <= 1:
        return "Very Low Difference"
    elif value <= 5:
        return "Low Difference"
    elif value <= 20:
        return "Moderate Difference"
    else:
        return "High Difference"

df["Discrepancy_Category"] = (
    df["Percentage_Difference"].apply(classify_difference)
)

# Display category counts
print("\nDISCREPANCY ANALYSIS")
print("=" * 50)

print(
    df["Discrepancy_Category"]
    .value_counts()
    .to_string()
)

print("\nMedian percentage difference:")
print(df["Percentage_Difference"].median())

print("\nStates with high differences:")
print(
    df[df["Discrepancy_Category"] == "High Difference"][
        ["State", "OpenCity_Accidents",
         "NCRB_Accidents", "Percentage_Difference"]
    ].to_string(index=False)
)

# Save results
output_file = OUTPUT_DIR / "source_discrepancy_analysis.csv"

df.to_csv(output_file, index=False)

print("\nSaved to:", output_file)
