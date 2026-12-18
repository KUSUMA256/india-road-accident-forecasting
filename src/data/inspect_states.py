
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

df = pd.read_csv(
    BASE_DIR / "dataset/processed/state_year_accidents.csv"
)

print("ALL STATE NAMES")
print("=" * 40)

for state in sorted(df["State"].unique()):
    print(state)

print("\nHighest accident counts:")
print(
    df.sort_values("Accidents", ascending=False)
      .head(10)
      .to_string(index=False)
)
df = df[df["State"] != "All India"].copy()