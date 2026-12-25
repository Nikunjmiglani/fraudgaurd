
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/processed/preprocessed"
OUTPUT_DIR = ROOT / "reports/drift"

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

FEATURES = [c for c in train.columns if c != "Class"]


def calculate_psi(reference, comparison, bins=10):
    reference = np.asarray(reference, dtype=float)
    comparison = np.asarray(comparison, dtype=float)

    edges = np.unique(
        np.quantile(reference, np.linspace(0, 1, bins + 1))
    )

    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(reference, bins=edges)
    cmp_counts, _ = np.histogram(comparison, bins=edges)

    ref_pct = np.clip(ref_counts / len(reference), 1e-6, None)
    cmp_pct = np.clip(cmp_counts / len(comparison), 1e-6, None)

    return float(
        np.sum((cmp_pct - ref_pct) * np.log(cmp_pct / ref_pct))
    )


def analyze_class(class_value, class_name):
    reference = train[train["Class"] == class_value]
    comparison = test[test["Class"] == class_value]

    print(f"\n========== {class_name.upper()} TRANSACTIONS ==========")
    print("Training samples:", len(reference))
    print("Test samples:", len(comparison))

    results = []

    for feature in FEATURES:
        ref = reference[feature].to_numpy()
        cmp = comparison[feature].to_numpy()

        ks = ks_2samp(ref, cmp, method="auto")

        results.append({
            "class": class_name,
            "feature": feature,
            "psi": calculate_psi(ref, cmp),
            "ks_statistic": float(ks.statistic),
            "ks_p_value": float(ks.pvalue),
            "train_mean": float(np.mean(ref)),
            "test_mean": float(np.mean(cmp)),
        })

    result_df = pd.DataFrame(results)
    result_df = result_df.sort_values("psi", ascending=False)

    print("\nTop 10 drifting features:")
    print(
        result_df.head(10).round(5).to_string(index=False)
    )

    return result_df


def main():
    print("\n========== CLASS-CONDITIONAL DRIFT ANALYSIS ==========")

    legitimate = analyze_class(0, "legitimate")
    fraud = analyze_class(1, "fraud")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    combined = pd.concat([legitimate, fraud], ignore_index=True)

    output = OUTPUT_DIR / "class_conditional_drift.csv"
    combined.to_csv(output, index=False)

    print("\nSaved:", output.relative_to(ROOT))
    print("\n========== ANALYSIS COMPLETED ==========")


if __name__ == "__main__":
    main()
