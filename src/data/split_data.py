
"""
FraudGuard MLOps
Phase 3.2: Chronological Dataset Splitting

Creates reproducible train, validation and test datasets.
Transactions sharing the same timestamp remain together.
"""

import json
from pathlib import Path

import pandas as pd


# Configuration
INPUT_PATH = Path("data/processed/creditcard_deduplicated.csv")
OUTPUT_DIR = Path("data/processed/splits")

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15


def chronological_split(df):
    """Split chronologically without separating identical timestamps."""

    df = df.sort_values("Time").reset_index(drop=True)

    unique_times = df["Time"].unique()

    train_cut = unique_times[int(len(unique_times) * TRAIN_RATIO)]
    validation_cut = unique_times[
        int(len(unique_times) * (TRAIN_RATIO + VALIDATION_RATIO))
    ]

    train = df[df["Time"] < train_cut].copy()

    validation = df[
        (df["Time"] >= train_cut) &
        (df["Time"] < validation_cut)
    ].copy()

    test = df[df["Time"] >= validation_cut].copy()

    return train, validation, test


def get_split_summary(name, data):
    """Generate partition statistics."""

    total = len(data)
    fraud = int(data["Class"].sum())

    return {
        "partition": name,
        "total_transactions": total,
        "fraud_transactions": fraud,
        "legitimate_transactions": total - fraud,
        "fraud_percentage": round(
            float(data["Class"].mean() * 100), 6
        ),
        "minimum_time": float(data["Time"].min()),
        "maximum_time": float(data["Time"].max())
    }


def main():

    print("\n========== FRAUDGUARD DATA SPLITTING ==========")

    # Load cleaned dataset
    df = pd.read_csv(INPUT_PATH)

    if df.empty:
        raise ValueError("Input dataset is empty.")

    if df["Time"].isna().any():
        raise ValueError("Time contains missing values.")

    if not df["Class"].isin([0, 1]).all():
        raise ValueError("Class must contain only 0 and 1.")

    print("Original dataset shape:", df.shape)

    # Perform chronological splitting
    train, validation, test = chronological_split(df)

    splits = {
        "train": train,
        "validation": validation,
        "test": test
    }

    # Validate partitions
    assert len(train) + len(validation) + len(test) == len(df)

    assert train["Time"].max() < validation["Time"].min()
    assert validation["Time"].max() < test["Time"].min()

    total_fraud = sum(
        int(part["Class"].sum()) for part in splits.values()
    )

    assert total_fraud == int(df["Class"].sum())

    print("\n========== PARTITION STATISTICS ==========")

    summary = {}

    for name, part in splits.items():

        summary[name] = get_split_summary(name, part)

        print(f"\n{name.upper()}")
        print("Transactions:", len(part))
        print("Fraud:", int(part["Class"].sum()))
        print(
            "Fraud percentage:",
            round(part["Class"].mean() * 100, 5)
        )
        print(
            "Time range:",
            part["Time"].min(),
            "-",
            part["Time"].max()
        )

    # Save partition datasets
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, part in splits.items():

        output_path = OUTPUT_DIR / f"{name}.csv"

        part.to_csv(output_path, index=False)

        print(f"\nSaved: {output_path}")

    # Save metadata
    metadata = {
        "project": "FraudGuard MLOps",
        "phase": "3.2",
        "method": "Chronological timestamp-grouped split",
        "train_target_ratio": TRAIN_RATIO,
        "validation_target_ratio": VALIDATION_RATIO,
        "test_target_ratio": 1 - TRAIN_RATIO - VALIDATION_RATIO,
        "total_transactions": len(df),
        "total_fraud_transactions": total_fraud,
        "total_legitimate_transactions": len(df) - total_fraud,
        "splits": summary,
        "validation_checks": {
            "all_rows_accounted_for": True,
            "all_fraud_cases_accounted_for": True,
            "chronological_order_preserved": True,
            "identical_timestamps_kept_together": True
        }
    }

    metadata_path = OUTPUT_DIR / "split_summary.json"

    with open(metadata_path, "w") as file:
        json.dump(metadata, file, indent=4)

    print("\nSaved metadata:", metadata_path)

    print("\n========== SPLITTING COMPLETED ==========")
    print("Total transactions:", len(df))
    print("Total fraud transactions:", total_fraud)
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
