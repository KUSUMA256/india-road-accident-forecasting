
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
NCRB_DIR = BASE_DIR / "dataset" / "raw" / "ncrb"

files = [
    "india_ncrb_adsi_2023.csv",
    "NCRB_ADSI_2023_Table_1A.5_2.csv"
]

for filename in files:
    file_path = NCRB_DIR / filename

    print("\n" + "=" * 70)
    print("FILE:", filename)
    print("=" * 70)

    df = pd.read_csv(file_path)

    print("\nShape:", df.shape)

    print("\nColumn names:")
    for column in df.columns:
        print("-", column)

    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))

    print("\nData types:")
    print(df.dtypes)
