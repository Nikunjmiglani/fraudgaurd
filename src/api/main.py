
import json
import math
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

TRACKING_DB = ROOT / "mlflow.db"
PREPROCESSOR_PATH = ROOT / "models/preprocessing/preprocessor.joblib"
THRESHOLD_PATH = ROOT / "models/baseline/operating_threshold.json"

MODEL_NAME = "FraudGuard_LogisticRegression"
MODEL_VERSION = "1"
MODEL_URI = f"models:/{MODEL_NAME}/{MODEL_VERSION}"

mlflow.set_tracking_uri(
    f"sqlite:///{TRACKING_DB.as_posix()}"
)

RAW_FEATURES = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)

MODEL_FEATURES = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount_log1p"]
)


# --------------------------------------------------
# GLOBAL STATE
# --------------------------------------------------

model = None
preprocessor = None
threshold = None


# --------------------------------------------------
# REQUEST SCHEMA
# --------------------------------------------------

class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: dict[str, Any] = Field(
        ...,
        description=(
            "Raw transaction features: Time, V1-V28 and Amount. "
            "Do not include Class."
        ),
    )


# --------------------------------------------------
# LOAD ARTIFACTS
# --------------------------------------------------

def load_artifacts():
    global model, preprocessor, threshold

    required_files = [
        TRACKING_DB,
        PREPROCESSOR_PATH,
        THRESHOLD_PATH,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required artifact not found: {path}"
            )

    # Load the exact fitted training preprocessor.
    loaded_preprocessor = joblib.load(PREPROCESSOR_PATH)

    # Verify expected feature names.
    actual_features = list(
        loaded_preprocessor.feature_names_in_
    )

    if actual_features != MODEL_FEATURES:
        raise ValueError(
            "Preprocessor feature order does not match API schema."
        )

    # Load frozen operating threshold.
    with open(THRESHOLD_PATH, "r") as file:
        threshold_config = json.load(file)

    loaded_threshold = float(
        threshold_config["selected_threshold"]
    )

    if not 0 < loaded_threshold < 1:
        raise ValueError("Invalid operating threshold.")

    # Load registered MLflow model version.
    loaded_model = mlflow.sklearn.load_model(MODEL_URI)

    preprocessor = loaded_preprocessor
    model = loaded_model
    threshold = loaded_threshold

    print("\nFraudGuard model loaded successfully.")
    print("Model:", MODEL_NAME)
    print("Version:", MODEL_VERSION)
    print("Raw input features:", len(RAW_FEATURES))
    print("Model input features:", len(MODEL_FEATURES))
    print("Threshold:", threshold)


# --------------------------------------------------
# APPLICATION LIFECYCLE
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="FraudGuard API",
    description=(
        "Credit card fraud detection using raw transaction "
        "features, fitted preprocessing and an MLflow model."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------
# FEATURE PREPARATION
# --------------------------------------------------

def prepare_features(raw_features: dict[str, Any]) -> pd.DataFrame:

    expected = set(RAW_FEATURES)
    supplied = set(raw_features.keys())

    missing = sorted(expected - supplied)
    extra = sorted(supplied - expected)

    if missing or extra:
        raise ValueError(
            f"Invalid feature schema. Missing: {missing}. "
            f"Unexpected: {extra}."
        )

    values = {}

    for name in RAW_FEATURES:
        try:
            value = float(raw_features[name])
        except (TypeError, ValueError):
            raise ValueError(
                f"Feature '{name}' must be numeric."
            )

        if not math.isfinite(value):
            raise ValueError(
                f"Feature '{name}' must be finite."
            )

        values[name] = value

    if values["Time"] < 0:
        raise ValueError("Time cannot be negative.")

    if values["Amount"] < 0:
        raise ValueError("Amount cannot be negative.")

    # Preserve the original feature engineering logic.
    engineered = {
        name: values[name]
        for name in RAW_FEATURES
        if name != "Amount"
    }

    engineered["Amount_log1p"] = np.log1p(
        values["Amount"]
    )

    feature_df = pd.DataFrame(
        [[engineered[name] for name in MODEL_FEATURES]],
        columns=MODEL_FEATURES,
    )

    # Use the fitted training preprocessor.
    transformed = preprocessor.transform(feature_df)

    return pd.DataFrame(
        transformed,
        columns=MODEL_FEATURES,
    )


# --------------------------------------------------
# ENDPOINTS
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "project": "FraudGuard MLOps",
        "message": "Credit Card Fraud Detection API",
        "version": "2.0.0",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": (
            "healthy"
            if model is not None and preprocessor is not None
            else "unavailable"
        ),
        "model_loaded": model is not None,
        "preprocessor_loaded": preprocessor is not None,
    }


@app.get("/model-info")
def model_info():

    if model is None or preprocessor is None:
        raise HTTPException(
            status_code=503,
            detail="Model or preprocessor is unavailable.",
        )

    return {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "model_type": "Logistic Regression",
        "raw_input_features": RAW_FEATURES,
        "model_input_features": MODEL_FEATURES,
        "feature_count": len(MODEL_FEATURES),
        "preprocessor": "Saved StandardScaler",
        "operating_threshold": threshold,
    }


@app.post("/predict")
def predict(request: PredictionRequest):

    if model is None or preprocessor is None:
        raise HTTPException(
            status_code=503,
            detail="Inference service is unavailable.",
        )

    try:
        transformed_features = prepare_features(
            request.features
        )

        fraud_probability = float(
            model.predict_proba(transformed_features)[0][1]
        )

        prediction = int(
            fraud_probability >= threshold
        )

        return {
            "prediction": prediction,
            "label": (
                "FRAUD"
                if prediction == 1
                else "LEGITIMATE"
            ),
            "fraud_probability": round(
                fraud_probability, 6
            ),
            "operating_threshold": threshold,
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
        }

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal error.",
        )
