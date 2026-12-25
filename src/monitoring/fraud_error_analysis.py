
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/processed/preprocessed"
PREDICTION_FILE = (
    ROOT / "reports/tables/logistic_regression_test_predictions.csv"
)
OUTPUT_DIR = ROOT / "reports/drift"

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
predictions = pd.read_csv(PREDICTION_FILE)

if len(test) != len(predictions):
    raise ValueError("Test and prediction row counts do not match.")

if not np.array_equal(
    test["Class"].to_numpy(),
    predictions["actual"].to_numpy()
):
    raise ValueError("Test labels and predictions are not aligned.")

# Attach model outputs to test data.
test = test.copy()
test["fraud_probability"] = predictions["fraud_probability"]
test["predicted"] = predictions["predicted"]

# Isolate fraud cases.
train_fraud = train[train["Class"] == 1]
test_fraud = test[test["Class"] == 1]

detected = test_fraud[test_fraud["predicted"] == 1]
missed = test_fraud[test_fraud["predicted"] == 0]

FEATURES = [
    col for col in train.columns
    if col not in ["Class", "Time"]
]

print("\n========== FRAUD ERROR ANALYSIS ==========")

print("Training frauds:", len(train_fraud))
print("Test frauds:", len(test_fraud))
print("Detected frauds:", len(detected))
print("Missed frauds:", len(missed))

print("\nProbability distribution:")

print(
    test_fraud.groupby("predicted")["fraud_probability"]
    .agg(["count", "mean", "median", "min", "max"])
    .rename(index={0: "Missed", 1: "Detected"})
    .round(5)
)

# Compare missed frauds against training fraud distribution.
results = []

for feature in FEATURES:
    train_values = train_fraud[feature].to_numpy()
    detected_values = detected[feature].to_numpy()
    missed_values = missed[feature].to_numpy()

    train_mean = float(np.mean(train_values))
    train_std = float(np.std(train_values))

    if train_std > 0:
        detected_shift = (
            float(np.mean(detected_values)) - train_mean
        ) / train_std

        missed_shift = (
            float(np.mean(missed_values)) - train_mean
        ) / train_std
    else:
        detected_shift = 0.0
        missed_shift = 0.0

    results.append({
        "feature": feature,
        "train_fraud_mean": train_mean,
        "detected_test_fraud_mean": float(
            np.mean(detected_values)
        ),
        "missed_test_fraud_mean": float(
            np.mean(missed_values)
        ),
        "detected_standardized_shift": detected_shift,
        "missed_standardized_shift": missed_shift,
        "missed_median": float(np.median(missed_values)),
    })

report = pd.DataFrame(results)

report["absolute_missed_shift"] = (
    report["missed_standardized_shift"].abs()
)

report = report.sort_values(
    "absolute_missed_shift",
    ascending=False
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

report_path = OUTPUT_DIR / "fraud_error_feature_analysis.csv"
report.to_csv(report_path, index=False)

missed_path = OUTPUT_DIR / "missed_fraud_cases.csv"

missed_output = missed.copy()
missed_output.insert(
    0, "test_row_index", missed_output.index
)

missed_output.to_csv(missed_path, index=False)

print("\n========== FEATURES MOST DIFFERENT IN MISSED FRAUDS ==========")

print(
    report.head(15)[
        [
            "feature",
            "detected_standardized_shift",
            "missed_standardized_shift",
        ]
    ].round(4).to_string(index=False)
)

print("\n========== MISSED FRAUD CASES ==========")

print(
    missed_output[
        ["test_row_index", "fraud_probability"]
    ].sort_values("fraud_probability").to_string(index=False)
)

print("\nSaved:", report_path.relative_to(ROOT))
print("Saved:", missed_path.relative_to(ROOT))

print("\n========== ERROR ANALYSIS COMPLETED ==========")
