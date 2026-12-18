
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
RESULT_DIR = BASE_DIR / "results"

files = {
    "Random Forest": "random_forest_classifier_metrics.csv",
    "MLP": "mlp_classifier_metrics.csv",
    "TabNet": "tabnet_classifier_metrics.csv",
    "Tabular Transformer": "tabular_transformer_metrics.csv",
    "GCN-GRU": "gcn_gru_metrics.csv"
}

all_results = []

for model_name, filename in files.items():

    file_path = RESULT_DIR / filename

    if not file_path.exists():
        print("Missing file:", filename)
        continue

    df = pd.read_csv(file_path)

    # Select test results
    test_row = df[df["Dataset"].str.lower() == "test"]

    if test_row.empty:
        print("Test results not found:", filename)
        continue

    row = test_row.iloc[0]

    # Handle different metric column names
    precision_col = (
        "Precision" if "Precision" in df.columns
        else "Precision_Macro"
    )

    recall_col = (
        "Recall" if "Recall" in df.columns
        else "Recall_Macro"
    )

    f1_col = (
        "F1-score" if "F1-score" in df.columns
        else "F1_Macro"
    )

    all_results.append({
        "Model": model_name,
        "Accuracy": row["Accuracy"],
        "Precision": row[precision_col],
        "Recall": row[recall_col],
        "F1-score": row[f1_col]
    })

if not all_results:
    raise ValueError("No model results were found.")

comparison = pd.DataFrame(all_results)

comparison = comparison.sort_values(
    "Accuracy",
    ascending=False
)

comparison.to_csv(
    RESULT_DIR / "all_models_comparison.csv",
    index=False
)

print("\nFINAL MODEL COMPARISON")
print("=" * 65)

print(
    comparison.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1-score": "{:.4f}".format
        }
    )
)

print("\nSaved to:")
print(RESULT_DIR / "all_models_comparison.csv")
