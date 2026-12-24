
import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_PATH = "data/processed/creditcard_deduplicated.csv"

FIGURES_DIR = "reports/figures"
TABLES_DIR = "reports/tables"
REPORT_DIR = "reports/eda"

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

print("\n========== LOADING DATA ==========\n")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully.")
print("Shape:", df.shape)


# --------------------------------------------------
# 2. BASIC DATA INSPECTION
# --------------------------------------------------

print("\n========== DATA INSPECTION ==========\n")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nDescriptive statistics:")
print(df.describe().T)

df.describe().T.to_csv(
    f"{TABLES_DIR}/descriptive_statistics.csv"
)


# --------------------------------------------------
# 3. DATA QUALITY ANALYSIS
# --------------------------------------------------

print("\n========== DATA QUALITY ==========\n")

missing_values = df.isnull().sum()

missing_report = pd.DataFrame({
    "missing_count": missing_values,
    "missing_percentage": (
        missing_values / len(df)
    ) * 100
})

print("\nMissing values:")
print(missing_report)

missing_report.to_csv(
    f"{TABLES_DIR}/missing_values.csv"
)

duplicate_count = df.duplicated().sum()

print("\nDuplicate rows:", duplicate_count)

print("\nDuplicate rows by target class:")
print(
    df[df.duplicated(keep=False)]
    ["Class"]
    .value_counts()
)

print("\nData types:")
print(df.dtypes)

print("\nInvalid target values:")
print(df[~df["Class"].isin([0, 1])].shape[0])


# --------------------------------------------------
# 4. CLASS DISTRIBUTION
# --------------------------------------------------

print("\n========== CLASS DISTRIBUTION ==========\n")

class_counts = df["Class"].value_counts().sort_index()

print(class_counts)

fraud_percentage = (
    df["Class"].mean() * 100
)

print(f"\nFraud percentage: {fraud_percentage:.4f}%")

print(
    "Class imbalance ratio:",
    class_counts[0] / class_counts[1]
)


plt.figure(figsize=(9, 6))

ax = sns.countplot(
    data=df,
    x="Class"
)

ax.set_yscale("log")

for container in ax.containers:
    ax.bar_label(container, fmt="%.0f", padding=4)

plt.title("Transaction Class Distribution (Log Scale)")
plt.xlabel("Class (0 = Legitimate, 1 = Fraud)")
plt.ylabel("Number of Transactions (Log Scale)")

plt.savefig(
    f"{FIGURES_DIR}/class_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()



# --------------------------------------------------
# 5. TRANSACTION AMOUNT ANALYSIS
# --------------------------------------------------

print("\n========== AMOUNT ANALYSIS ==========\n")

print(
    df.groupby("Class")["Amount"]
    .describe()
)

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df,
    x="Class",
    y="Amount"
)

plt.yscale("symlog")

plt.title("Transaction Amount by Class")
plt.xlabel("Class")
plt.ylabel("Transaction Amount (Symmetric Log Scale)")

plt.savefig(
    f"{FIGURES_DIR}/amount_boxplot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 6. TRANSACTION TIME ANALYSIS
# --------------------------------------------------

plt.figure(figsize=(12, 5))

sns.histplot(
    data=df,
    x="Time",
    hue="Class",
    bins=100,
    element="step",
    stat="density",
    common_norm=False
)

plt.title("Transaction Time Distribution")
plt.xlabel("Time (Seconds)")
plt.ylabel("Density")

plt.savefig(
    f"{FIGURES_DIR}/time_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 7. AMOUNT DISTRIBUTION BY CLASS
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.histplot(
    data=df[df["Class"] == 0],
    x="Amount",
    bins=100,
    stat="density",
    color="steelblue",
    label="Legitimate",
    element="step",
    fill=False
)

sns.histplot(
    data=df[df["Class"] == 1],
    x="Amount",
    bins=50,
    stat="density",
    color="red",
    label="Fraud",
    element="step",
    fill=False
)

plt.xscale("symlog")
plt.title("Transaction Amount Distribution by Class")
plt.legend()

plt.savefig(
    f"{FIGURES_DIR}/amount_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 8. CORRELATION ANALYSIS
# --------------------------------------------------

correlation = df.corr(numeric_only=True)

plt.figure(figsize=(18, 14))

sns.heatmap(
    correlation,
    cmap="coolwarm",
    center=0,
    annot=False
)

plt.title("Feature Correlation Heatmap")

plt.savefig(
    f"{FIGURES_DIR}/correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

target_correlation = (
    correlation["Class"]
    .drop("Class")
    .sort_values()
)

print("\n========== TARGET CORRELATION ==========\n")
print(target_correlation)

target_correlation.to_csv(
    f"{TABLES_DIR}/target_correlations.csv"
)


# Top 15 features by absolute correlation with target

top_features = (
    target_correlation.abs()
    .sort_values(ascending=False)
    .head(15)
    .index
)

top_correlations = (
    target_correlation.loc[top_features]
    .sort_values()
)

plt.figure(figsize=(10, 7))

sns.barplot(
    x=top_correlations.values,
    y=top_correlations.index
)

plt.axvline(0, color="black", linewidth=0.8)

plt.title("Top 15 Features Correlated with Fraud")
plt.xlabel("Pearson Correlation with Class")
plt.ylabel("Feature")

plt.savefig(
    f"{FIGURES_DIR}/target_correlation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()



# --------------------------------------------------
# 9. FEATURE DISTRIBUTION ANALYSIS
# --------------------------------------------------

features = [
    col for col in df.columns
    if col.startswith("V")
]

# Plot selected features to avoid an unreadable chart.
selected_features = [
    "V1", "V2", "V3", "V4",
    "V10", "V11", "V12", "V14"
]

for feature in selected_features:

    plt.figure(figsize=(9, 5))

    sns.kdeplot(
        data=df,
        x=feature,
        hue="Class",
        common_norm=False
    )

    plt.title(f"{feature} Distribution by Class")

    plt.savefig(
        f"{FIGURES_DIR}/{feature}_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# --------------------------------------------------
# 10. SAVE EDA SUMMARY
# --------------------------------------------------

summary = {
    "rows": int(df.shape[0]),
    "columns": int(df.shape[1]),
    "missing_values": int(df.isnull().sum().sum()),
    "duplicate_rows": int(duplicate_count),
    "fraud_transactions": int(class_counts[1]),
    "legitimate_transactions": int(class_counts[0]),
    "fraud_percentage": float(fraud_percentage),
    "class_imbalance_ratio": float(
        class_counts[0] / class_counts[1]
    )
}

with open(
    f"{REPORT_DIR}/eda_summary.json",
    "w"
) as file:

    json.dump(summary, file, indent=4)

print("\n========== EDA COMPLETE ==========")

print(json.dumps(summary, indent=4))

print("\nReports saved inside reports/")
