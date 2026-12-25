
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models/baseline/logistic_regression.joblib"
TEST_PATH = ROOT / "data/processed/preprocessed/test.csv"
PREDICTION_PATH = (
    ROOT / "reports/tables/logistic_regression_test_predictions.csv"
)
OUTPUT_DIR = ROOT / "reports/drift"


def main():
    print("\n========== LOGISTIC REGRESSION COEFFICIENT ANALYSIS ==========")

    model = joblib.load(MODEL_PATH)

    test = pd.read_csv(TEST_PATH)
    predictions = pd.read_csv(PREDICTION_PATH)

    X = test.drop(columns=["Class"])
    y = test["Class"].to_numpy()

    if not np.array_equal(y, predictions["actual"].to_numpy()):
        raise ValueError("Prediction and test labels are misaligned.")

    if hasattr(model, "feature_names_in_"):
        X = X[list(model.feature_names_in_)]

    feature_names = X.columns.to_list()

    # Logistic regression decision function gives log-odds.
    decision_scores = model.decision_function(X)

    # Each feature's individual contribution to the log-odds.
    contributions = (
        X.to_numpy() * model.coef_[0]
    )

    contribution_df = pd.DataFrame(
        contributions,
        columns=feature_names
    )

    contribution_df["actual"] = y
    contribution_df["fraud_probability"] = (
        predictions["fraud_probability"].to_numpy()
    )
    contribution_df["predicted"] = (
        predictions["predicted"].to_numpy()
    )
    contribution_df["decision_score"] = decision_scores

    missed = contribution_df[
        (contribution_df["actual"] == 1)
        & (contribution_df["predicted"] == 0)
    ]

    detected = contribution_df[
        (contribution_df["actual"] == 1)
        & (contribution_df["predicted"] == 1)
    ]

    # Model coefficient ranking.
    coefficients = pd.DataFrame({
        "feature": feature_names,
        "coefficient": model.coef_[0]
    })

    coefficients["absolute_coefficient"] = (
        coefficients["coefficient"].abs()
    )

    coefficients = coefficients.sort_values(
        "absolute_coefficient",
        ascending=False
    )

    print("\nTop 15 model coefficients:")
    print(
        coefficients.head(15).round(5).to_string(index=False)
    )

    # Average contributions among missed and detected frauds.
    contribution_summary = pd.DataFrame({
        "missed_fraud_mean_contribution": (
            missed[feature_names].mean()
        ),
        "detected_fraud_mean_contribution": (
            detected[feature_names].mean()
        )
    })

    contribution_summary["difference"] = (
        contribution_summary["missed_fraud_mean_contribution"]
        - contribution_summary["detected_fraud_mean_contribution"]
    )

    contribution_summary["absolute_difference"] = (
        contribution_summary["difference"].abs()
    )

    contribution_summary = contribution_summary.sort_values(
        "absolute_difference",
        ascending=False
    )

    print("\nTop 15 contribution differences:")
    print(
        contribution_summary.head(15).round(5).to_string()
    )

    # Identify strongest negative feature contributions per missed fraud.
    missed_details = missed.copy()

    missed_details.insert(
        0,
        "test_row_index",
        missed.index
    )

    missed_details = missed_details[
        ["test_row_index", "fraud_probability", "decision_score"]
        + feature_names
    ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    coefficients.to_csv(
        OUTPUT_DIR / "logistic_coefficients.csv",
        index=False
    )

    contribution_summary.to_csv(
        OUTPUT_DIR / "logistic_contribution_comparison.csv"
    )

    missed_details.to_csv(
        OUTPUT_DIR / "missed_fraud_contributions.csv",
        index=False
    )

    print("\nSaved:")
    print("reports/drift/logistic_coefficients.csv")
    print("reports/drift/logistic_contribution_comparison.csv")
    print("reports/drift/missed_fraud_contributions.csv")

    print("\n========== ANALYSIS COMPLETED ==========")


if __name__ == "__main__":
    main()
