from pathlib import Path
import math

import mlflow


ROOT = Path(__file__).resolve().parents[2]

TRACKING_DB = ROOT / "mlflow.db"
ARTIFACT_DIR = ROOT / "mlartifacts"

EXPERIMENT_NAME = "FraudGuard-Model-Experiments"


def configure_mlflow():
    """Configure local MLflow tracking and experiment storage."""

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    tracking_uri = f"sqlite:///{TRACKING_DB.as_posix()}"

    mlflow.set_tracking_uri(tracking_uri)

    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)

    if experiment is None:
        mlflow.create_experiment(
            name=EXPERIMENT_NAME,
            artifact_location=ARTIFACT_DIR.as_uri(),
        )

    mlflow.set_experiment(EXPERIMENT_NAME)


def log_training_run(
    run_name,
    params,
    metrics,
    model_path,
    artifacts=None,
    tags=None,
):
    """
    Log one completed model-training run to MLflow.

    Parameters and metrics are logged separately.
    The existing joblib model and supporting reports are stored
    as run artifacts.
    """

    configure_mlflow()

    with mlflow.start_run(run_name=run_name):

        # Record model parameters and experiment configuration.
        clean_params = {}

        for key, value in params.items():
            if value is not None:
                clean_params[key] = str(value)

        mlflow.log_params(clean_params)

        # Record numeric metrics only.
        clean_metrics = {}

        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                if math.isfinite(float(value)):
                    clean_metrics[key] = float(value)

        if clean_metrics:
            mlflow.log_metrics(clean_metrics)

        # Add descriptive tags.
        default_tags = {
            "project": "FraudGuard",
            "dataset": "creditcard-deduplicated",
            "evaluation_split": "validation",
            "tracking_stage": "model-development",
        }

        if tags:
            default_tags.update(tags)

        mlflow.set_tags(default_tags)

        # Store the trained model file.
        model_path = Path(model_path)

        if model_path.exists():
            mlflow.log_artifact(
                str(model_path),
                artifact_path="model",
            )
        else:
            raise FileNotFoundError(
                f"Model artifact not found: {model_path}"
            )

        # Store supporting reports and prediction files.
        if artifacts:
            for artifact in artifacts:
                artifact_path = Path(artifact)

                if artifact_path.exists():
                    mlflow.log_artifact(str(artifact_path))
                else:
                    print(
                        f"Warning: artifact not found: {artifact_path}"
                    )

        print("MLflow run logged successfully.")
        print("Run name:", run_name)
        print("Run ID:", mlflow.active_run().info.run_id)
