
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

OPEN_DIR = BASE_DIR / "dataset" / "raw" / "opencity"
NCRB_DIR = BASE_DIR / "dataset" / "raw" / "ncrb"
OUTPUT_DIR = BASE_DIR / "dataset" / "processed"

# Load datasets
opencity = pd.read_csv(
    OPEN_DIR / "road-accidents-2024-states-road-accidents.csv"
)

ncrb = pd.read_csv(
    NCRB_DIR / "india_ncrb_adsi_2023.csv"
)

# Select required columns
opencity = opencity[["State", "2023 Accidents"]].copy()

ncrb = ncrb[
    ["location_name", "road_accidents_total_2023"]
].copy()

# Rename columns
opencity.columns = ["State", "OpenCity_Accidents"]
ncrb.columns = ["State", "NCRB_Accidents"]

# Convert comma-separated OpenCity values to numbers
opencity["OpenCity_Accidents"] = pd.to_numeric(
    opencity["OpenCity_Accidents"]
    .astype(str)
    .str.replace(",", "", regex=False),
    errors="coerce"
)

ncrb["NCRB_Accidents"] = pd.to_numeric(
    ncrb["NCRB_Accidents"], errors="coerce"
)

# Remove empty and national aggregate rows
opencity = opencity.dropna(subset=["State", "OpenCity_Accidents"])
ncrb = ncrb.dropna(subset=["State", "NCRB_Accidents"])

opencity["State"] = opencity["State"].str.strip()
ncrb["State"] = ncrb["State"].str.strip()

opencity = opencity[
    opencity["State"].str.lower() != "all india"
].copy()

# Standardize different spellings of state names
aliases = {
    "Andaman and Nicobar Islands": "Andaman & Nicobar Islands",
    "Dadra and Nagar Haveli and Daman and Diu":
        "Dadra & Nagar Haveli and Daman & Diu",
    "Jammu and Kashmir": "J & K #"
}

opencity["State"] = opencity["State"].replace(aliases)
ncrb["State"] = ncrb["State"].replace(aliases)

# Keep only NCRB records matching OpenCity state/UT names
valid_states = set(opencity["State"])

ncrb = ncrb[ncrb["State"].isin(valid_states)].copy()

# Merge state-level records
comparison = pd.merge(
    opencity,
    ncrb,
    on="State",
    how="outer",
    indicator=True
)

# Calculate differences
comparison["Difference"] = (
    comparison["OpenCity_Accidents"]
    - comparison["NCRB_Accidents"]
)

comparison["Absolute_Difference"] = (
    comparison["Difference"].abs()
)

comparison["Percentage_Difference"] = (
    comparison["Absolute_Difference"]
    / comparison["NCRB_Accidents"].replace(0, pd.NA)
) * 100

# Save results
output_file = OUTPUT_DIR / "source_comparison_2023.csv"
comparison.to_csv(output_file, index=False)

# Display results
print("\nCORRECTED 2023 SOURCE COMPARISON")
print("=" * 60)

print("Matched states:", (comparison["_merge"] == "both").sum())
print("OpenCity only:", (comparison["_merge"] == "left_only").sum())
print("NCRB only:", (comparison["_merge"] == "right_only").sum())

print("\nState-wise comparison:")
print(comparison.to_string(index=False))

matched = comparison[comparison["_merge"] == "both"]

print("\nCOMPARISON SUMMARY")
print("-" * 40)
print("Mean absolute difference:",
      matched["Absolute_Difference"].mean())

print("Mean percentage difference:",
      matched["Percentage_Difference"].mean())

print("\nSaved to:", output_file)
