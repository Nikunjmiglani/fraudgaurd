
from pathlib import Path

import json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/processed/preprocessed"
OUTPUT_DIR = ROOT / "reports/drift"

DATASETS = {
    "train": DATA_DIR / "train.csv",
    "validation": DATA_DIR / "validation.csv",
    "test": DATA_DIR / "test.csv",
}

EPSILON = 1e-6
N_BINS = 10


def calculate_psi(reference, comparison):
    """Calculate PSI using quantile bins from the reference data."""

    reference = np.asarray(reference, dtype=float)
    comparison = np.asarray(comparison, dtype=float)

    quantiles = np.linspace(0, 1, N_BINS + 1)
    edges = np.unique(np.quantile(reference, quantiles))

    # Handle constant reference features.
    if len(edges) < 2:
        reference_pct = np.array([1.0])
        comparison_pct = np.array([1.0])
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf

        reference_counts, _ = np.histogram(reference, bins=edges)
        comparison_counts, _ = np.histogram(comparison, bins=edges)

        reference_pct = reference_counts / len(reference)
        comparison_pct = comparison_counts / len(comparison)

    # Smoothing prevents division by zero and log(0).
    reference_pct = np.clip(reference_pct, EPSILON, None)
    comparison_pct = np.clip(comparison_pct, EPSILON, None)

    psi = np.sum(
        (comparison_pct - reference_pct)
        * np.log(comparison_pct / reference_pct)
    )

    return float(psi)


def calculate_feature_drift(reference_df, comparison_df, comparison_name):
    results = []

    features = [
        col for col in reference_df.columns
        if col != "Class"
    ]

    for feature in features:
        reference = reference_df[feature].to_numpy(dtype=float)
        comparison = comparison_df[feature].to_numpy(dtype=float)

        ks_result = ks_2samp(
            reference,
            comparison,
            alternative="two-sided",
            method="auto"
        )

        reference_mean = float(np.mean(reference))
        comparison_mean = float(np.mean(comparison))

        reference_std = float(np.std(reference))
        comparison_std = float(np.std(comparison))

        pooled_std = np.sqrt(
            (reference_std ** 2 + comparison_std ** 2) / 2
        )

        if pooled_std > 0:
            standardized_mean_shift = (
                comparison_mean - reference_mean
            ) / pooled_std
        else:
            standardized_mean_shift = 0.0

        psi = calculate_psi(reference, comparison)

        results.append({
            "comparison": comparison_name,
            "feature": feature,
            "psi": psi,
            "ks_statistic": float(ks_result.statistic),
            "ks_p_value": float(ks_result.pvalue),
            "reference_mean": reference_mean,
            "comparison_mean": comparison_mean,
            "reference_std": reference_std,
            "comparison_std": comparison_std,
            "standardized_mean_shift": float(
                standardized_mean_shift
            ),
            "is_time_feature": feature == "Time",
        })

    return pd.DataFrame(results)


def psi_interpretation(value):
    if value < 0.10:
        return "Low"
    elif value < 0.25:
        return "Moderate"
    return "High"


def main():
    print("\n========== FRAUDGUARD DATA DRIFT DIAGNOSTIC ==========")

    datasets = {
        name: pd.read_csv(path)
        for name, path in DATASETS.items()
    }

    train = datasets["train"]
    validation = datasets["validation"]
    test = datasets["test"]

    print("\nDataset sizes:")
    for name, df in datasets.items():
        print(
            f"{name}: {len(df)} rows | "
            f"{int(df['Class'].sum())} frauds"
        )

    print("\nFraud prevalence:")
    for name, df in datasets.items():
        print(
            f"{name}: "
            f"{df['Class'].mean() * 100:.5f}%"
        )

    comparisons = [
        ("train_vs_validation", train, validation),
        ("train_vs_test", train, test),
    ]

    all_results = []

    for name, reference, comparison in comparisons:
        result = calculate_feature_drift(
            reference,
            comparison,
            name
        )

        all_results.append(result)

    report = pd.concat(all_results, ignore_index=True)

    report["psi_interpretation"] = report["psi"].apply(
        psi_interpretation
    )

    # Save complete feature-level results.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = OUTPUT_DIR / "feature_drift_report.csv"
    report.to_csv(report_path, index=False)

    # Exclude Time from the actionable feature ranking:
    # it is an elapsed-time index and naturally increases chronologically.
    actionable = report[
        ~report["is_time_feature"]
    ].copy()

    actionable = actionable.sort_values(
        ["comparison", "psi"],
        ascending=[True, False]
    )

    ranking_path = OUTPUT_DIR / "feature_drift_ranking.csv"
    actionable.to_csv(ranking_path, index=False)

    summary = {
        "reference_dataset": "train",
        "comparisons": {}
    }

    for name, group in report.groupby("comparison"):
        non_time = group[~group["is_time_feature"]]

        summary["comparisons"][name] = {
            "features_analyzed": int(len(group)),
            "high_psi_features": int(
                (non_time["psi"] >= 0.25).sum()
            ),
            "moderate_psi_features": int(
                (
                    (non_time["psi"] >= 0.10)
                    & (non_time["psi"] < 0.25)
                ).sum()
            ),
            "low_psi_features": int(
                (non_time["psi"] < 0.10).sum()
            ),
            "average_psi_excluding_time": float(
                non_time["psi"].mean()
            ),
        }

    summary_path = OUTPUT_DIR / "drift_summary.json"

    with open(summary_path, "w") as file:
        json.dump(summary, file, indent=4)

    print("\n========== DRIFT SUMMARY ==========")
    print(json.dumps(summary, indent=4))

    print("\n========== TOP 10 DRIFTING FEATURES ==========")

    for comparison_name in actionable["comparison"].unique():
        print(f"\n{comparison_name}")

        top_features = actionable[
            actionable["comparison"] == comparison_name
        ].head(10)

        print(
            top_features[
                ["feature", "psi", "ks_statistic", "ks_p_value"]
            ].round(5).to_string(index=False)
        )

    print("\nSaved:", report_path.relative_to(ROOT))
    print("Saved:", ranking_path.relative_to(ROOT))
    print("Saved:", summary_path.relative_to(ROOT))

    print("\n========== DRIFT DIAGNOSTIC COMPLETED ==========")


if __name__ == "__main__":
    main()
