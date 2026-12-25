# FraudGuard MLOps

An end-to-end **credit-card fraud detection and MLOps portfolio project**. FraudGuard takes transaction-level features, prepares them consistently, scores transactions with a registered machine-learning model, and exposes predictions through a containerized FastAPI service.

> **Project status:** Portfolio prototype / end-to-end engineering demonstration. It is not a production banking fraud platform. The best test-set recall among the evaluated models was 83.33%, below the original 90% target.

## What it does

- Performs data-quality checks, exploratory analysis, duplicate analysis, and class-imbalance analysis.
- Uses chronological train/validation/test splits to better reflect prediction on later transactions.
- Engineers `Amount_log1p` and fits a reusable `StandardScaler`-based preprocessing pipeline on training data only.
- Trains and compares Logistic Regression, Random Forest, and XGBoost.
- Selects a Logistic Regression operating threshold using validation data, then evaluates on the later test period.
- Tracks experiments with MLflow and registers model versions.
- Exposes raw-feature predictions through FastAPI, applying the same feature engineering and preprocessing pipeline used during training.
- Packages the API with Docker and Docker Compose.
- Runs API unit tests and a Docker image build through GitHub Actions.
- Produces custom data-drift, class-conditional drift, missed-fraud, and model-comparison diagnostics using PSI and KS statistics.

## Results

The cleaned dataset contains **283,726 transactions**, including **473 fraud cases** (approximately **0.167%**). The data is highly imbalanced: about 599 legitimate transactions per fraud case.

### Held-out test comparison

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | TP | FP | FN | Alerts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 24.43% | 79.63% | 0.3739 | 0.7029 | 0.9779 | 43 | 133 | 11 | 176 |
| Random Forest | 17.53% | 81.48% | 0.2885 | 0.7759 | 0.9548 | 44 | 207 | 10 | 251 |
| XGBoost | 12.97% | 83.33% | 0.2244 | 0.7828 | 0.9762 | 45 | 302 | 9 | 347 |

**Interpretation:** XGBoost found the largest share of test frauds at its validation-selected threshold, but generated more false alerts. Logistic Regression had the best precision and lowest alert volume. None achieved 90% recall on the held-out test set. Thresholds were selected using validation data; the test set was used for evaluation and post-hoc diagnostics, so it must not be described as untouched for future tuning.

### Important validation note

Thresholds were selected to target at least 90% recall on validation data. The final Logistic Regression threshold was `0.868451625954715`. On test data it achieved 79.63% recall. This gap is an important result, not something to conceal or fix by tuning against the same test set.

## Architecture

```text
Raw transaction features
        |
        v
Input validation (FastAPI / Pydantic)
        |
        v
Feature engineering (Amount_log1p)
        |
        v
Saved preprocessing pipeline (StandardScaler)
        |
        v
MLflow Model Registry
        |
        v
Fraud probability + frozen decision threshold
        |
        v
Prediction response (fraud / legitimate)
```

Training and evaluation are separate from inference. The API accepts the 30 raw dataset features (`Time`, `V1`–`V28`, `Amount`); it derives `Amount_log1p` and transforms the features before calling the registered Logistic Regression model.

## Technology stack

- **Language:** Python
- **Data / ML:** Pandas, NumPy, scikit-learn, XGBoost, joblib
- **Experiment tracking / registry:** MLflow
- **API:** FastAPI, Pydantic, Uvicorn
- **Testing:** pytest, FastAPI TestClient
- **Packaging:** Docker, Docker Compose
- **Automation:** GitHub Actions
- **Diagnostics:** custom PSI and Kolmogorov–Smirnov (KS) analysis

## Repository structure

```text
.
├── .github/workflows/ci.yml       # CI: install, compile, test, Docker build
├── data/                          # Local data; raw/processed files are ignored
├── models/                        # Local model/preprocessor artifacts; ignored
├── reports/
│   ├── drift/                     # Drift and error-analysis outputs
│   ├── metrics/                   # Model metrics and leaderboard
│   └── tables/                    # Selected analysis tables
├── src/
│   ├── api/                       # FastAPI inference service
│   ├── data/                      # Chronological splitting
│   ├── features/                  # Feature engineering and preprocessing
│   ├── monitoring/                # Drift and error diagnostics
│   ├── registry/                  # MLflow model registration
│   └── tracking/                  # MLflow experiment logging
├── tests/                         # API tests
├── Dockerfile
├── compose.yaml
├── requirements-api.txt
└── requirements-dev.txt
```

Local datasets, trained model artifacts, the MLflow database, and MLflow artifact directories are intentionally excluded from Git. The API container uses a local mounted project directory for those runtime artifacts; a clean clone therefore needs the dataset/model setup steps before the full service can start.

## Run locally

### 1. Create and activate an environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

### 2. Prepare project artifacts

The runtime expects the following locally generated artifacts:

- `models/preprocessing/preprocessor.joblib`
- `models/baseline/operating_threshold.json`
- MLflow tracking database and artifact store containing registered model `FraudGuard_LogisticRegression`, version `1`

The dataset is available from the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). It is not committed to this repository. Reproduce the data preparation, training, tracking, and registry steps before starting the API.

### 3. Run API tests

```bash
python -m pytest -v tests/test_api.py
```

The API tests use mocked model/preprocessor components to test request validation and endpoint behavior independently of local MLflow artifacts.

### 4. Start the API

```bash
uvicorn src.api.main:app --reload
```

- Health: `http://127.0.0.1:8000/health`
- Model information: `http://127.0.0.1:8000/model-info`
- Interactive API docs: `http://127.0.0.1:8000/docs`

### 5. Run with Docker Compose

With Docker Desktop running and the local MLflow/model/preprocessor artifacts available:

```bash
docker compose up --build -d
docker compose ps
docker compose logs -f fraudguard-api
```

Stop the service:

```bash
docker compose down
```

The Docker image build in CI verifies packaging; the CI workflow does not boot the API with real MLflow artifacts.

## API request format

`POST /predict` accepts raw input features, not scaled features:

```json
{
  "features": {
    "Time": 0.0,
    "V1": -1.35,
    "V2": -0.07,
    "V3": 2.54,
    "V4": 1.38,
    "V5": -0.34,
    "V6": 0.46,
    "V7": 0.24,
    "V8": 0.10,
    "V9": 0.36,
    "V10": 0.09,
    "V11": -0.55,
    "V12": -0.62,
    "V13": -0.99,
    "V14": -0.31,
    "V15": 1.47,
    "V16": -0.47,
    "V17": 0.21,
    "V18": 0.03,
    "V19": 0.40,
    "V20": 0.25,
    "V21": -0.02,
    "V22": 0.28,
    "V23": -0.11,
    "V24": 0.07,
    "V25": 0.13,
    "V26": -0.19,
    "V27": 0.13,
    "V28": -0.02,
    "Amount": 149.62
  }
}
```

The values above illustrate the request shape only; use the committed `sample_raw_request.json` for a complete example. The API validates required keys, rejects extra keys and non-finite/non-numeric values, engineers `Amount_log1p`, applies the saved preprocessor, and returns a probability and threshold-based label.

## Monitoring findings

- Overall train-to-test feature distributions showed meaningful shifts: average PSI excluding `Time` was approximately 0.185; five features were in the high-PSI bucket under the project's heuristic thresholds.
- Legitimate and fraud classes were also analyzed separately. Fraud-class drift estimates were large for several PCA components, but the test fraud sample contained only 54 cases, so those estimates are noisy.
- Nine test fraud cases were missed by all three models at their selected thresholds.
- These are diagnostic signals, not proof that drift caused missed detections. `V1`–`V28` are PCA-transformed features and do not have directly interpretable business meanings.

## Limitations and next steps

1. **Recall target not met on test:** no model reached 90% recall. Do not tune on the existing test set; use a new later-period holdout or rolling/temporal validation for further experiments.
2. **No automated retraining:** monitoring reports are generated by scripts; there is no scheduled retraining, approval gate, or automatic deployment.
3. **No production observability:** add structured logs, request metrics, latency/error monitoring, alerting, and drift dashboards.
4. **Security hardening:** add authentication/authorization, rate limiting, secrets management, dependency scanning, and container hardening before exposing the API.
5. **Reproducible clean-clone setup:** document and automate the process that creates the local MLflow database, artifacts, preprocessor, threshold file, and registered model.
6. **Deployment validation:** add CI integration tests that start a container with controlled test artifacts, then verify health and prediction endpoints.
7. **Model governance:** define approval/promotion criteria, rollback behavior, model-card documentation, and a retraining policy.

## Dataset and responsible use

The project uses the public Kaggle Credit Card Fraud Detection dataset. Its `V1`–`V28` fields are anonymized PCA components; the model does not learn interpretable merchant/customer behavior from raw banking records. This is an educational portfolio system and must not be used to make real financial decisions.

## Author

**Nikunj Miglani** — B.Tech Computer Science (Cyber Security)

For questions or improvements, open an issue or pull request in this repository.
