
"""
FraudGuard MLOps
Phase 3.4: Scaling and Reusable Preprocessing Pipeline

Important:
- Fit preprocessing only on training data.
- Validation and test data are transformed using
  the already-fitted training preprocessing object.
- Original Amount is retained in source datasets,
  but excluded from model inputs.
"""

import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler


INPUT_DIR = Path("data/processed/engineered")
OUTPUT_DIR = Path("data/processed/preprocessed")
MODEL_DIR = Path("models/preprocessing")

SPLITS = ["train", "validation", "test"]

FEATURE_COLUMNS = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount_log1p"]
)

TARGET_COLUMN = "Class"


def load_splits():

    datasets = {}

    for split in SPLITS:

        path = INPUT_DIR / f"{split}.csv"

        if not path.exists():
            raise FileNotFoundError(
                f"Missing engineered dataset: {path}"
            )

        datasets[split] = pd.read_csv(path)

    return datasets


def validate_datasets(datasets):

    for name, df in datasets.items():

        missing = set(
            FEATURE_COLUMNS + [TARGET_COLUMN]
        ) - set(df.columns)

        if missing:
            raise ValueError(
                f"{name} is missing columns: {missing}"
            )

        if df[FEATURE_COLUMNS].isna().any().any():
            raise ValueError(
                f"Missing feature values in {name}"
            )

        if not df[FEATURE_COLUMNS].apply(
            lambda col: pd.api.types.is_numeric_dtype(col)
        ).all():
            raise ValueError(
                f"Non-numeric features found in {name}"
            )


def main():

    print("\n========== FRAUDGUARD PREPROCESSING ==========")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    datasets = load_splits()

    validate_datasets(datasets)

    # Separate features and target
    X_train = datasets["train"][FEATURE_COLUMNS]
    y_train = datasets["train"][TARGET_COLUMN]

    X_val = datasets["validation"][FEATURE_COLUMNS]
    y_val = datasets["validation"][TARGET_COLUMN]

    X_test = datasets["test"][FEATURE_COLUMNS]
    y_test = datasets["test"][TARGET_COLUMN]

    # Create preprocessing transformer
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "scaler",
                StandardScaler(),
                FEATURE_COLUMNS
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )

    # Fit ONLY on training data
    X_train_scaled = preprocessor.fit_transform(X_train)

    # Transform validation and test without fitting again
    X_val_scaled = preprocessor.transform(X_val)
    X_test_scaled = preprocessor.transform(X_test)

    # Convert back to DataFrames with feature names
    def create_dataframe(data, index):

        return pd.DataFrame(
            data,
            columns=FEATURE_COLUMNS,
            index=index
        )

    processed = {
        "train": create_dataframe(
            X_train_scaled, X_train.index
        ),
        "validation": create_dataframe(
            X_val_scaled, X_val.index
        ),
        "test": create_dataframe(
            X_test_scaled, X_test.index
        )
    }

    targets = {
        "train": y_train,
        "validation": y_val,
        "test": y_test
    }

    # Save processed datasets
    for name in SPLITS:

        output = processed[name].copy()

        output[TARGET_COLUMN] = targets[name].values

        output_path = OUTPUT_DIR / f"{name}.csv"

        output.to_csv(output_path, index=False)

        print(f"\n{name.upper()}")
        print("Shape:", output.shape)
        print("Fraud:", int(output[TARGET_COLUMN].sum()))
        print("Saved:", output_path)

    # Save fitted preprocessing object
    pipeline_path = MODEL_DIR / "preprocessor.joblib"

    joblib.dump(preprocessor, pipeline_path)

    # Save preprocessing metadata
    metadata = {
        "phase": "3.4",
        "scaler": "StandardScaler",
        "fit_dataset": "train",
        "transformed_datasets": SPLITS,
        "features": FEATURE_COLUMNS,
        "excluded_columns": ["Amount", "Class"],
        "fit_on_validation": False,
        "fit_on_test": False,
        "preprocessor_path": str(pipeline_path)
    }

    metadata_path = OUTPUT_DIR / "preprocessing_summary.json"

    with open(metadata_path, "w") as file:
        json.dump(metadata, file, indent=4)

    print("\n========== PREPROCESSING COMPLETED ==========")
    print("Saved preprocessor:", pipeline_path)
    print("Saved metadata:", metadata_path)


if __name__ == "__main__":
    main()
