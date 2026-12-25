
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

TEST_PATH = ROOT / "data/processed/preprocessed/test.csv"

PREDICTIONS = {
    "Logistic Regression": (
        ROOT / "reports/tables/logistic_regression_test_predictions.csv"
    ),
    "Random Forest": (
        ROOT / "reports/tables/random_forest_test_predictions.csv"
    ),
    "XGBoost": (
        ROOT / "reports/tables/xgboost_test_predictions.csv"
    ),
}


def main():
    print("\n========== COMMON MISSED FRAUD ANALYSIS ==========")

    test = pd.read_csv(TEST_PATH)
    y = test["Class"].to_numpy()

    combined = pd.DataFrame({
        "test_row_index": np.arange(len(test)),
        "actual": y,
    })

    for name, path in PREDICTIONS.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

        predictions = pd.read_csv(path)

        if not np.array_equal(y, predictions["actual"].to_numpy()):
            raise ValueError(f"Misaligned predictions: {name}")

        combined[f"{name}_probability"] = (
            predictions["fraud_probability"].to_numpy()
        )

        combined[f"{name}_predicted"] = (
            predictions["predicted"].to_numpy()
        )

    frauds = combined[combined["actual"] == 1].copy()

    prediction_columns = [
        f"{name}_predicted" for name in PREDICTIONS
    ]

    probability_columns = [
        f"{name}_probability" for name in PREDICTIONS
    ]

    frauds["models_detecting"] = frauds[prediction_columns].sum(axis=1)

    frauds["models_missing"] = 3 - frauds["models_detecting"]

    common_misses = frauds[
        frauds["models_detecting"] == 0
    ].copy()

    print("\nFraud cases by number of models detecting them:")
    print(
        frauds["models_detecting"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\n========== COMMONLY MISSED FRAUDS ==========")

    print(
        common_misses[
            ["test_row_index"] + probability_columns
        ].to_string(index=False)
    )

    print("\n========== RECOVERED FRAUDS ==========")

    recovered = frauds[
        frauds["models_detecting"] > 0
    ].copy()

    print(
        recovered[
            ["test_row_index", "models_detecting"]
            + probability_columns
        ].to_string(index=False)
    )

    feature_columns = [
        column for column in test.columns
        if column != "Class"
    ]

    common_indices = common_misses["test_row_index"].to_numpy()

    common_features = test.iloc[common_indices][feature_columns]

    print("\n========== COMMON MISS FEATURE PROFILE ==========")

    print(
        common_features.describe()
        .T[["mean", "std", "min", "max"]]
        .round(4)
        .to_string()
    )

    output_dir = ROOT / "reports/drift"
    output_dir.mkdir(parents=True, exist_ok=True)

    common_misses.to_csv(
        output_dir / "common_missed_frauds.csv",
        index=False
    )

    frauds.to_csv(
        output_dir / "all_test_fraud_detection_matrix.csv",
        index=False
    )

    print("\nSaved:")
    print("reports/drift/common_missed_frauds.csv")
    print("reports/drift/all_test_fraud_detection_matrix.csv")

    print("\n========== ANALYSIS COMPLETED ==========")


if __name__ == "__main__":
    main()
