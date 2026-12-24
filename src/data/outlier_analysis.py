
import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = "data/processed/creditcard_deduplicated.csv"

FIGURES_DIR = "reports/figures"
TABLES_DIR = "reports/tables"

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("\n========== OUTLIER ANALYSIS ==========\n")

features = ["Amount", "Time"] + [
    f"V{i}" for i in range(1, 29)
]

# --------------------------------------------------
# 1. IQR-BASED OUTLIER DETECTION
# --------------------------------------------------

outlier_results = []

for feature in features:

    Q1 = df[feature].quantile(0.25)
    Q3 = df[feature].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = (
        (df[feature] < lower_bound) |
        (df[feature] > upper_bound)
    )

    outlier_results.append({
        "feature": feature,
        "Q1": Q1,
        "Q3": Q3,
        "IQR": IQR,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "outlier_count": int(outliers.sum()),
        "outlier_percentage": (
            outliers.mean() * 100
        )
    })

outlier_df = pd.DataFrame(outlier_results)

outlier_df = outlier_df.sort_values(
    "outlier_count",
    ascending=False
)

outlier_df.to_csv(
    f"{TABLES_DIR}/outlier_analysis.csv",
    index=False
)

print("Top 10 features with most IQR outliers:")

print(
    outlier_df[
        ["feature", "outlier_count", "outlier_percentage"]
    ].head(10)
)


# --------------------------------------------------
# 2. AMOUNT DISTRIBUTION BY CLASS
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df,
    x="Class",
    y="Amount",
    showfliers=False
)

plt.title("Transaction Amount Distribution by Class")
plt.xlabel("Class (0 = Legitimate, 1 = Fraud)")
plt.ylabel("Transaction Amount")

plt.savefig(
    f"{FIGURES_DIR}/amount_boxplot_by_class.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 3. LOG-TRANSFORMED AMOUNT DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="Amount",
    hue="Class",
    bins=60,
    element="step",
    stat="density",
    common_norm=False
)

plt.xscale("symlog")

plt.title("Transaction Amount Distribution by Class")
plt.xlabel("Transaction Amount (Symmetric Log Scale)")
plt.ylabel("Density")

plt.savefig(
    f"{FIGURES_DIR}/amount_distribution_by_class.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 4. SELECTED PCA FEATURE DISTRIBUTIONS
# --------------------------------------------------

selected_features = ["V10", "V12", "V14", "V17"]

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10)
)

for feature, ax in zip(
    selected_features,
    axes.flatten()
):

    sns.boxplot(
        data=df,
        x="Class",
        y=feature,
        showfliers=False,
        ax=ax
    )

    ax.set_title(
        f"{feature} Distribution by Class"
    )

plt.tight_layout()

plt.savefig(
    f"{FIGURES_DIR}/selected_feature_boxplots.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 5. SAVE SUMMARY
# --------------------------------------------------

summary = {
    "features_analyzed": len(features),
    "total_iqr_outliers": int(
        outlier_df["outlier_count"].sum()
    ),
    "features_with_outliers": int(
        (outlier_df["outlier_count"] > 0).sum()
    ),
    "top_outlier_feature": str(
        outlier_df.iloc[0]["feature"]
    ),
    "outlier_policy": (
        "Outliers are identified for analysis "
        "but are not automatically removed."
    )
}

with open(
    "reports/eda/outlier_summary.json",
    "w"
) as file:

    json.dump(summary, file, indent=4)

print("\n========== OUTLIER ANALYSIS COMPLETE ==========")

print(json.dumps(summary, indent=4))
