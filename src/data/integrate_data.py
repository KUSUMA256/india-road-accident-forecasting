
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "dataset" / "raw" / "opencity"
OUTPUT_DIR = BASE_DIR / "dataset" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load state-wise accident dataset
file_path = RAW_DIR / "road-accidents-2024-states-road-accidents.csv"

df = pd.read_csv(file_path)

# Convert accident count columns to numeric
year_columns = [
    "2020 Accidents",
    "2021 Accidents",
    "2022 Accidents",
    "2023 Accidents",
    "2024 Accidents"
]

for col in year_columns:
    df[col] = (
        df[col].astype(str)
        .str.replace(",", "", regex=False)
    )
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Convert wide format into state-year format
master_df = df.melt(
    id_vars=["State"],
    value_vars=year_columns,
    var_name="Year",
    value_name="Accidents"
)

master_df["Year"] = (
    master_df["Year"].str.extract(r"(\d{4})").astype(int)
)

# Remove invalid records
master_df = master_df.dropna(subset=["State", "Accidents"])
master_df["State"] = master_df["State"].str.strip()

# Remove national aggregate row
master_df = master_df[
    master_df["State"].str.lower() != "all india"
].copy()

# Save master dataset
output_file = OUTPUT_DIR / "state_year_accidents.csv"
master_df.to_csv(output_file, index=False)

print("MASTER DATASET CREATED")
print("Shape:", master_df.shape)
print("\nPreview:")
print(master_df.head(10))
print("\nMissing values:")
print(master_df.isnull().sum())
print("\nSaved to:", output_file)
