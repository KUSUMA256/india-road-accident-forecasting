
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

FILE = (
    BASE_DIR / "dataset/processed/"
    "reliability_aware_dataset.csv"
)

df = pd.read_csv(FILE)

print("RELIABILITY-AWARE DATASET VALIDATION")
print("=" * 50)

print("Total records:", len(df))
print("Unique states:", df["State"].nunique())
print("Years:", sorted(df["Year"].unique()))

print("\nDuplicate state-year records:")
print(df.duplicated(["State", "Year"]).sum())

print("\nAgreement scores by year:")
print(df.groupby("Year")["Source_Agreement_Score"].count())

print("\nMissing values:")
print(df.isnull().sum())

print("\nAgreement score range:")
print(df["Source_Agreement_Score"].describe())

print("\nInvalid agreement scores:")
invalid = df[
    (df["Source_Agreement_Score"] < 0) |
    (df["Source_Agreement_Score"] > 1)
]
print(len(invalid))

print("\nValidation completed.")
