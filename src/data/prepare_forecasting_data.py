
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "dataset" / "processed"

df = pd.read_csv(DATA_DIR / "graph_aligned_accidents.csv")

df = df.sort_values(["State", "Year"]).copy()

# Target: next year's accident count for the same state
df["Target_Next_Year_Accidents"] = (
    df.groupby("State")["Accidents"].shift(-1)
)

df["Target_Year"] = (
    df.groupby("State")["Year"].shift(-1)
)

# Keep only rows for which the next-year target exists
forecast_df = df.dropna(
    subset=["Target_Next_Year_Accidents"]
).copy()

forecast_df["Target_Year"] = (
    forecast_df["Target_Year"].astype(int)
)

output_file = DATA_DIR / "forecasting_dataset.csv"
forecast_df.to_csv(output_file, index=False)

print("FORECASTING DATASET")
print("=" * 50)

print("Original dataset shape:", df.shape)
print("Forecasting dataset shape:", forecast_df.shape)

print("\nRecords by input year:")
print(forecast_df.groupby("Year").size())

print("\nTarget year distribution:")
print(forecast_df.groupby("Target_Year").size())

print("\nMissing values:")
print(forecast_df.isnull().sum())

print("\nPreview:")
print(
    forecast_df[
        [
            "State",
            "Year",
            "Accidents",
            "Target_Year",
            "Target_Next_Year_Accidents"
        ]
    ].head(15).to_string(index=False)
)

print("\nSaved to:", output_file)
