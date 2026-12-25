
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import pandas as pd

from mlflow import MlflowClient
from mlflow.models import infer_signature


ROOT = Path(__file__).resolve().parents[2]

TRACKING_DB = ROOT / "mlflow.db"
DATA_DIR = ROOT / "data/processed/preprocessed"
MODEL_DIR = ROOT / "models"

EXPERIMENT_NAME = "FraudGuard-Model-Experiments"

mlflow.set_tracking_uri(f"sqlite:///{TRACKING_DB.as_posix()}")

client = MlflowClient()


MODELS = [
    {
        "run_name": "logistic-regression-baseline",
        "model_name": "FraudGuard_LogisticRegression",
        "model_path": MODEL_DIR / "baseline/logistic_regression.joblib",
        "flavor": "sklearn",
        "description": (
            "Logistic Regression baseline for credit card fraud detection. "
            "Trained on chronological training data."
        ),
    },
   {
    "run_name": "random-forest-baseline",
    "model_name": "FraudGuard_RandomForest",
    "model_path": MODEL_DIR / "random_forest/random_forest.joblib",
    "flavor": "sklearn",
    "skops_trusted_types": [
        "sklearn.tree._tree.Tree"
    ],
    "description": (
        "Random Forest classifier for credit card fraud detection. "
        "Uses class-balanced subsampling."
    ),
},
    {
        "run_name": "xgboost-baseline",
        "model_name": "FraudGuard_XGBoost",
        "model_path": MODEL_DIR / "xgboost/xgboost.joblib",
        "flavor": "xgboost",
        "description": (
            "XGBoost classifier for credit card fraud detection. "
            "Uses scale_pos_weight for class imbalance."
        ),
    },
]


def get_original_run(run_name):
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)

    if experiment is None:
        raise RuntimeError(
            f"MLflow experiment not found: {EXPERIMENT_NAME}"
        )

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        output_format="list",
    )

    for run in runs:
        if run.info.run_name == run_name:
            return run

    raise RuntimeError(
        f"Original MLflow run not found: {run_name}"
    )


def already_registered(model_name, run_id):
    try:
        versions = client.search_model_versions(
            filter_string=f"name='{model_name}'"
        )

        return any(
            version.run_id == run_id
            for version in versions
        )

    except Exception:
        return False



def register_model(config, X_sample):
    print("\nRegistering:", config["model_name"])

    model_path = config["model_path"]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    original_run = get_original_run(config["run_name"])
    run_id = original_run.info.run_id

    if already_registered(config["model_name"], run_id):
        print("Already registered from this run. Skipping.")
        return

    model = joblib.load(model_path)

    input_example = X_sample.head(5).copy()
    output_example = model.predict(input_example)

    signature = infer_signature(
        input_example,
        output_example,
    )

    with mlflow.start_run(run_id=run_id):

        if config["flavor"] == "sklearn":

            sklearn_kwargs = {}

            if config.get("skops_trusted_types"):
                sklearn_kwargs["skops_trusted_types"] = (
                    config["skops_trusted_types"]
                )

            mlflow.sklearn.log_model(
                sk_model=model,
                name="mlflow_model",
                signature=signature,
                input_example=input_example,
                registered_model_name=config["model_name"],
                await_registration_for=300,
                **sklearn_kwargs,
            )

        elif config["flavor"] == "xgboost":

            mlflow.xgboost.log_model(
                xgb_model=model,
                name="mlflow_model",
                signature=signature,
                input_example=input_example,
                registered_model_name=config["model_name"],
                await_registration_for=300,
            )

        else:
            raise ValueError(
                f"Unsupported model flavor: {config['flavor']}"
            )

    client.update_registered_model(
        name=config["model_name"],
        description=config["description"],
    )

    versions = client.search_model_versions(
        filter_string=f"name='{config['model_name']}'"
    )

    matching_versions = [
        version for version in versions
        if version.run_id == run_id
    ]

    if matching_versions:
        version = max(
            matching_versions,
            key=lambda item: int(item.version),
        )

        client.set_model_version_tag(
            config["model_name"],
            version.version,
            "approval_status",
            "candidate",
        )

        client.set_model_version_tag(
            config["model_name"],
            version.version,
            "evaluation_split",
            "validation",
        )

        print("Registered version:", version.version)
        print("Source run:", run_id)
        print("Status: candidate")

    else:
        raise RuntimeError(
            f"Could not find registered version for "
            f"{config['model_name']}"
        )



def main():
    print("\n========== FRAUDGUARD MODEL REGISTRY ==========")

    # Load feature columns from the existing training dataset.
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    X_sample = train_df.drop(columns=["Class"]).head(5)

    for config in MODELS:
        register_model(config, X_sample)

    print("\n========== REGISTRATION SUMMARY ==========")

    for config in MODELS:
        try:
            versions = client.search_model_versions(
                filter_string=f"name='{config['model_name']}'"
            )

            print(f"\n{config['model_name']}")

            for version in versions:
                print(
                    f"Version: {version.version} | "
                    f"Stage: {version.current_stage} | "
                    f"Run: {version.run_id}"
                )

        except Exception as error:
            print("Registry lookup error:", error)

    print("\n========== REGISTRY SETUP COMPLETED ==========")


if __name__ == "__main__":
    main()
