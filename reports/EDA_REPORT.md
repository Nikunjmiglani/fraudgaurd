# FraudGuard MLOps - Exploratory Data Analysis

## 1. Dataset Overview

- Dataset: Credit Card Fraud Detection
- Original transactions: 284,807
- Cleaned transactions: 283,726
- Features: 30 input features
- Target: Class (0 = Legitimate, 1 = Fraud)

## 2. Data Quality

- Missing values: 0
- Duplicate groups: 773
- Extra duplicate occurrences: 1,081
- Fraud duplicate occurrences removed: 19
- Fraud transactions after deduplication: 473

## 3. Class Imbalance

- Legitimate transactions: 283,253
- Fraud transactions: 473
- Fraud percentage: 0.167%
- Class imbalance ratio: approximately 599:1

This severe class imbalance requires appropriate evaluation
metrics and class-imbalance handling during model training.

## 4. Correlation Analysis

Features showing notable negative correlation with fraud:

- V17
- V14
- V12
- V10

These features will be investigated during model development.

## 5. Outlier Analysis

- Features analyzed: 30
- Features containing IQR outliers: 29
- Total feature-level outlier flags: 367,659
- Highest outlier percentage: V27 (13.67%)

Outliers are retained because unusual transactions may
represent genuine fraudulent behavior.

## 6. Transaction Amount Analysis

Fraudulent transactions exhibit a different amount
distribution from legitimate transactions.

Fraud does not necessarily involve larger transaction amounts.

## 7. Temporal Analysis

Transactions were grouped into elapsed-hour intervals.

Highest observed fraud rates:

- Hour 26: 1.56%
- Hour 28: 1.52%
- Hour 2: 1.34%

These are exploratory observations, not established
predictive patterns.

## 8. Data Cleaning Decisions

- Duplicate transactions investigated and removed.
- Missing values checked.
- Outliers identified but retained.
- Original PCA-transformed features preserved.
- Target class distribution documented.

## 9. Next Steps

Phase 3 will implement:

- Leakage-safe train/test splitting.
- Feature preprocessing.
- Feature scaling where appropriate.
- Class imbalance handling.
- Baseline machine learning models.
- Reproducible preprocessing pipelines.

