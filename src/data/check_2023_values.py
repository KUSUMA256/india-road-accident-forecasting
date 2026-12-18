
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

opencity_file = (
    BASE_DIR / "dataset/raw/opencity/"
    "road-accidents-2024-states-road-accidents.csv"
)

ncrb_file = (
    BASE_DIR / "dataset/raw/ncrb/"
    "india_ncrb_adsi_2023.csv"
)

opencity = pd.read_csv(opencity_file)
ncrb = pd.read_csv(ncrb_file)

print("\nOPEN CITY 2023 VALUES")
print("=" * 50)

print(
    opencity[["State", "2023 Accidents"]]
    .to_string(index=False)
)

print("\nNCRB STATE-LEVEL VALUES")
print("=" * 50)

print(
    ncrb[["location_name", "road_accidents_total_2023"]]
    .head(40)
    .to_string(index=False)
)

print("\nOpenCity non-missing values:",
      opencity["2023 Accidents"].notna().sum())

print("NCRB records:", len(ncrb))
