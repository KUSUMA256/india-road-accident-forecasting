
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "dataset" / "processed"

df = pd.read_csv(DATA_DIR / "forecasting_dataset.csv")

# Use only records with an available previous-year value
model_df = df.dropna(
    subset=["Previous_Year_Accidents"]
).copy()

# Select predictors available consistently
feature_columns = [
    "Year",
    "Accidents",
    "Previous_Year_Accidents",
    "Accident_Change",
    "Accident_Percentage_Change",
    "State"
]

target_column = "Target_Next_Year_Accidents"

model_df = model_df[
    feature_columns + [
        "Target_Year",
        target_column,
        "Node_ID"
    ]
].copy()

# Remove rows with missing selected features
model_df = model_df.dropna(
    subset=feature_columns + [target_column]
)

output_file = DATA_DIR / "model_ready_dataset.csv"
model_df.to_csv(output_file, index=False)

print("MODEL-READY DATASET")
print("=" * 50)

print("Shape:", model_df.shape)
print("\nFeatures:")
print(feature_columns)

print("\nTarget:", target_column)

print("\nRecords by input year:")
print(model_df.groupby("Year").size())

print("\nRecords by target year:")
print(model_df.groupby("Target_Year").size())

print("\nMissing values:")
print(model_df.isnull().sum())

print("\nPreview:")
print(model_df.head(10).to_string(index=False))

print("\nSaved to:", output_file)
