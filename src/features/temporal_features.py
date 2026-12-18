
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "dataset" / "processed" / "state_year_accidents.csv"
OUTPUT_FILE = BASE_DIR / "dataset" / "processed" / "state_year_features.csv"

# Load cleaned master dataset
df = pd.read_csv(INPUT_FILE)

# Sort records state-wise and year-wise
df = df.sort_values(["State", "Year"]).reset_index(drop=True)

# Create historical accident features
df["Previous_Year_Accidents"] = (
    df.groupby("State")["Accidents"].shift(1)
)

df["Two_Year_Lag_Accidents"] = (
    df.groupby("State")["Accidents"].shift(2)
)

# Calculate year-over-year change
df["Accident_Change"] = (
    df["Accidents"] - df["Previous_Year_Accidents"]
)

# Calculate percentage change
df["Accident_Percentage_Change"] = (
    df["Accidents"].pct_change()
)

# Correct percentage change calculation state-wise
df["Accident_Percentage_Change"] = (
    df.groupby("State")["Accidents"].pct_change() * 100
)

# Save feature dataset
df.to_csv(OUTPUT_FILE, index=False)

print("TEMPORAL FEATURES CREATED")
print("--------------------------------")
print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nPreview:")
print(df.head(10).to_string(index=False))

print("\nMissing values:")
print(df.isnull().sum())

print("\nSaved to:", OUTPUT_FILE)
