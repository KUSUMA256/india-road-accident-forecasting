
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

file_path = BASE_DIR / "dataset/processed/state_year_accidents.csv"

df = pd.read_csv(file_path)

print("DATASET VALIDATION")
print("-" * 40)

print("Total records:", len(df))
print("Unique states:", df["State"].nunique())
print("Years:", sorted(df["Year"].unique()))

print("\nDuplicate records:")
print(df.duplicated(["State", "Year"]).sum())

print("\nRecords per year:")
print(df.groupby("Year").size())

print("\nRecords per state:")
print(df.groupby("State").size().value_counts().sort_index())

print("\nMissing state-year combinations:")

all_states = sorted(df["State"].unique())
all_years = sorted(df["Year"].unique())

expected = pd.MultiIndex.from_product(
    [all_states, all_years],
    names=["State", "Year"]
)

actual = pd.MultiIndex.from_frame(df[["State", "Year"]])

missing = expected.difference(actual)

print(list(missing))

print("\nAccident count statistics:")
print(df["Accidents"].describe())

print("\nValidation completed.")
