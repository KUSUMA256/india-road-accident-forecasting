
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models_saved"
RESULT_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

# Load chronological datasets
train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

# Use numeric predictors only
features = [
    "Year",
    "Accidents",
    "Previous_Year_Accidents",
    "Accident_Change",
    "Accident_Percentage_Change"
]

target = "Target_Next_Year_Accidents"

X_train = train_df[features]
y_train = train_df[target]

X_val = val_df[features]
y_val = val_df[target]

X_test = test_df[features]
y_test = test_df[target]

# Scale using training data only
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# Train Random Forest
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=5,
    min_samples_split=4,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_scaled, y_train)

# Evaluate validation and test predictions
val_predictions = model.predict(X_val_scaled)
test_predictions = model.predict(X_test_scaled)

def evaluate(actual, predicted, dataset_name):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    print(f"\n{dataset_name} RESULTS")
    print("-" * 40)
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {r2:.4f}")

    return {
        "Dataset": dataset_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

results = []

results.append(evaluate(y_val, val_predictions, "Validation"))
results.append(evaluate(y_test, test_predictions, "Test"))

# Save evaluation results
pd.DataFrame(results).to_csv(
    RESULT_DIR / "random_forest_metrics.csv",
    index=False
)

# Save test predictions
prediction_df = test_df[
    ["State", "Year", "Target_Year", target]
].copy()

prediction_df["Predicted_Accidents"] = test_predictions

prediction_df.to_csv(
    RESULT_DIR / "random_forest_test_predictions.csv",
    index=False
)

# Save model and scaler
joblib.dump(model, MODEL_DIR / "random_forest.pkl")
joblib.dump(scaler, MODEL_DIR / "random_forest_scaler.pkl")

print("\nSaved model:")
print(MODEL_DIR / "random_forest.pkl")

print("\nRandom Forest training completed!")
