
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = "data/processed/creditcard_deduplicated.csv"

FIGURES_DIR = "reports/figures"
TABLES_DIR = "reports/tables"

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("\n========== TEMPORAL FRAUD ANALYSIS ==========\n")

# Convert elapsed seconds into approximate hours
df["Hour"] = (df["Time"] // 3600).astype(int)

# --------------------------------------------------
# 1. TRANSACTION COUNT BY HOUR
# --------------------------------------------------

hourly_transactions = (
    df.groupby("Hour")
    .size()
    .reset_index(name="transaction_count")
)

hourly_transactions.to_csv(
    f"{TABLES_DIR}/hourly_transactions.csv",
    index=False
)

plt.figure(figsize=(12, 6))

sns.lineplot(
    data=hourly_transactions,
    x="Hour",
    y="transaction_count"
)

plt.title("Transaction Volume by Hour")
plt.xlabel("Elapsed Hour")
plt.ylabel("Number of Transactions")
plt.grid(alpha=0.3)

plt.savefig(
    f"{FIGURES_DIR}/hourly_transaction_volume.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 2. FRAUD TRANSACTIONS BY HOUR
# --------------------------------------------------

hourly_fraud = (
    df.groupby("Hour")
    .agg(
        total_transactions=("Class", "size"),
        fraud_transactions=("Class", "sum")
    )
)

hourly_fraud["fraud_rate"] = (
    hourly_fraud["fraud_transactions"] /
    hourly_fraud["total_transactions"] * 100
)

hourly_fraud.to_csv(
    f"{TABLES_DIR}/hourly_fraud_analysis.csv"
)

plt.figure(figsize=(12, 6))

sns.lineplot(
    data=hourly_fraud.reset_index(),
    x="Hour",
    y="fraud_rate"
)

plt.title("Fraud Rate by Elapsed Hour")
plt.xlabel("Elapsed Hour")
plt.ylabel("Fraud Rate (%)")
plt.grid(alpha=0.3)

plt.savefig(
    f"{FIGURES_DIR}/hourly_fraud_rate.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 3. FRAUD VS LEGITIMATE TIME DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(12, 6))

sns.kdeplot(
    data=df,
    x="Time",
    hue="Class",
    common_norm=False
)

plt.title("Transaction Time Distribution by Class")
plt.xlabel("Elapsed Time (Seconds)")
plt.ylabel("Density")

plt.savefig(
    f"{FIGURES_DIR}/time_distribution_by_class.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 4. SUMMARY
# --------------------------------------------------

print("Hourly fraud statistics:")
print(
    hourly_fraud.sort_values(
        "fraud_rate",
        ascending=False
    ).head(10)
)

print("\nTotal fraud transactions:", int(df["Class"].sum()))

print("Total legitimate transactions:",
      int((df["Class"] == 0).sum()))

print("\n========== TEMPORAL ANALYSIS COMPLETE ==========")
