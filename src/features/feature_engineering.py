
"""
FraudGuard MLOps
Phase 3.3: Feature Engineering

Transforms transaction amount while preserving original features.
No learned parameters are fitted during this stage.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd


INPUT_DIR = Path("data/processed/splits")
OUTPUT_DIR = Path("data/processed/engineered")

SPLIT_NAMES = ["train", "validation", "test"]


def engineer_features(df):
    """Apply deterministic feature transformations."""

    df = df.copy()

    if "Amount" not in df.columns:
        raise ValueError("Amount column is missing.")

    if df["Amount"].isna().any():
        raise ValueError("Amount contains missing values.")

    if (df["Amount"] < 0).any():
        raise ValueError("Amount contains negative values.")

    # Log transformation handles zero-valued amounts.
    df["Amount_log1p"] = np.log1p(df["Amount"])

    return df


def main():

    print("\n========== FRAUDGUARD FEATURE ENGINEERING ==========")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary = {}

    for split_name in SPLIT_NAMES:

        input_path = INPUT_DIR / f"{split_name}.csv"

        if not input_path.exists():
            raise FileNotFoundError(input_path)

        df = pd.read_csv(input_path)

        original_columns = df.columns.tolist()

        engineered_df = engineer_features(df)

        # Ensure original columns remain unchanged.
        assert engineered_df[original_columns].equals(df)

        # Verify engineered feature.
        assert np.isfinite(
            engineered_df["Amount_log1p"]
        ).all()

        assert (
            engineered_df["Amount_log1p"] >= 0
        ).all()

        output_path = OUTPUT_DIR / f"{split_name}.csv"

        engineered_df.to_csv(output_path, index=False)

        summary[split_name] = {
            "rows": len(engineered_df),
            "columns": len(engineered_df.columns),
            "original_features": len(original_columns),
            "engineered_features": ["Amount_log1p"],
            "fraud_transactions": int(
                engineered_df["Class"].sum()
            ),
            "amount_skewness_before": float(
                df["Amount"].skew()
            ),
            "amount_skewness_after": float(
                engineered_df["Amount_log1p"].skew()
            )
        }

        print(f"\n{split_name.upper()}")
        print("Shape:", engineered_df.shape)

        print(
            "Amount skewness before:",
            round(df["Amount"].skew(), 4)
        )

        print(
            "Amount skewness after:",
            round(engineered_df["Amount_log1p"].skew(), 4)
        )

        print("Saved:", output_path)

    metadata = {
        "phase": "3.3",
        "transformation": {
            "feature": "Amount_log1p",
            "formula": "log1p(Amount)",
            "original_amount_preserved": True,
            "fitted_parameters": False
        },
        "splits": summary
    }

    metadata_path = OUTPUT_DIR / "feature_engineering_summary.json"

    with open(metadata_path, "w") as file:
        json.dump(metadata, file, indent=4)

    print("\n========== FEATURE ENGINEERING COMPLETED ==========")
    print("Output directory:", OUTPUT_DIR)
    print("Metadata:", metadata_path)


if __name__ == "__main__":
    main()
