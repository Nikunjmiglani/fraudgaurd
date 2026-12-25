
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[2]

TEST_PATH = ROOT / "data/processed/preprocessed/test.csv"
LR_PRED_PATH = ROOT / "reports/tables/logistic_regression_test_predictions.csv"

MODELS = {
    "Logistic Regression": {
        "path": ROOT / "models/baseline/logistic_regression.joblib",
        "threshold": 0.868451625954715,
    },
    "Random Forest": {
        "path": ROOT / "models/random_forest/random_forest.joblib",
        "threshold": 0.02493944677069031,
    },
    "XGBoost": {
        "path": ROOT / "models/xgboost/xgboost.joblib",
        "threshold": 0.0112229986,
    },
}


def main():
    print("\n========== MODEL TEST DIAGNOSTIC ==========")

    test = pd.read_csv(TEST_PATH)
    lr_saved = pd.read_csv(LR_PRED_PATH)

    X = test.drop(columns=["Class"])
    y = test["Class"].to_numpy()

    if not np.array_equal(y, lr_saved["actual"].to_numpy()):
        raise ValueError("Logistic Regression predictions are misaligned.")

    results = {}
    summary = []

    for name, config in MODELS.items():
        print(f"\nEvaluating {name}...")

        model = joblib.load(config["path"])

        if name == "Logistic Regression":
            probabilities = lr_saved["fraud_probability"].to_numpy()
        else:
            if hasattr(model, "feature_names_in_"):
                model_X = X[list(model.feature_names_in_)]
            else:
                model_X = X

            probabilities = model.predict_proba(model_X)[:, 1]

        threshold = config["threshold"]
        predicted = (probabilities >= threshold).astype(int)

        prediction_filename = {
            "Logistic Regression": "logistic_regression_test_predictions.csv",
            "Random Forest": "random_forest_test_predictions.csv",
            "XGBoost": "xgboost_test_predictions.csv",
        }[name]

        prediction_df = pd.DataFrame({
            "actual": y,
            "fraud_probability": probabilities,
            "predicted": predicted,
        })

        prediction_path = ROOT / "reports/tables" / prediction_filename
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        prediction_df.to_csv(prediction_path, index=False)

        print(f"Saved predictions: {prediction_path.relative_to(ROOT)}")

        tn, fp, fn, tp = confusion_matrix(
            y, predicted, labels=[0, 1]
        ).ravel()

        results[name] = {
            "probabilities": probabilities,
            "predicted": predicted,
            "missed_indices": set(
                np.where((y == 1) & (predicted == 0))[0]
            ),
        }

        summary.append({
            "model": name,
            "threshold": threshold,
            "precision": precision_score(
                y, predicted, zero_division=0
            ),
            "recall": recall_score(y, predicted),
            "f1": f1_score(y, predicted),
            "pr_auc": average_precision_score(y, probabilities),
            "roc_auc": roc_auc_score(y, probabilities),
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
            "alerts": int(predicted.sum()),
        })

    summary_df = pd.DataFrame(summary)

    print("\n========== TEST DIAGNOSTIC SUMMARY ==========")
    print(summary_df.round(5).to_string(index=False))

    print("\n========== MISSED FRAUD OVERLAP ==========")

    for name, result in results.items():
        missed = sorted(result["missed_indices"])
        print(f"\n{name}: {len(missed)} missed frauds")
        print(missed)

    lr_missed = results["Logistic Regression"]["missed_indices"]

    for name in ["Random Forest", "XGBoost"]:
        recovered = (
            lr_missed - results[name]["missed_indices"]
        )
        still_missed = (
            lr_missed & results[name]["missed_indices"]
        )

        print(f"\n{name} compared with Logistic Regression:")
        print("LR missed cases recovered:", len(recovered))
        print("LR missed cases still missed:", len(still_missed))
        print("Recovered test row indices:", sorted(recovered))

    output_dir = ROOT / "reports/drift"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_df.to_csv(
        output_dir / "model_test_diagnostic_summary.csv",
        index=False
    )

    print("\nSaved: reports/drift/model_test_diagnostic_summary.csv")
    print("\n========== DIAGNOSTIC COMPLETED ==========")


if __name__ == "__main__":
    main()
