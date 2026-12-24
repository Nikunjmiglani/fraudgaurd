
import os
import json
import pandas as pd

DATA_PATH = "data/raw/creditcard.csv"

OUTPUT_DIR = "reports/tables"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load original dataset
df = pd.read_csv(DATA_PATH)

print("\n========== DUPLICATE ANALYSIS ==========\n")

# Identify all exact duplicate groups
group_sizes = (
    df.groupby(
        list(df.columns),
        dropna=False,
        sort=False
    )
    .size()
    .reset_index(name="copies")
)

duplicate_groups = group_sizes[
    group_sizes["copies"] > 1
].copy()

duplicate_groups["extra_copies"] = (
    duplicate_groups["copies"] - 1
)

# Overall statistics
total_duplicate_groups = len(duplicate_groups)

total_rows_in_groups = int(
    duplicate_groups["copies"].sum()
)

extra_duplicate_rows = int(
    duplicate_groups["extra_copies"].sum()
)

print("Total duplicate groups:", total_duplicate_groups)

print("Rows participating in duplicate groups:",
      total_rows_in_groups)

print("Extra duplicate occurrences:",
      extra_duplicate_rows)

print("\n========== DUPLICATES BY CLASS ==========\n")

class_analysis = (
    duplicate_groups.groupby("Class")
    .agg(
        duplicate_groups=("copies", "size"),
        rows_in_groups=("copies", "sum"),
        extra_copies=("extra_copies", "sum"),
        maximum_copies=("copies", "max")
    )
)

print(class_analysis)

class_analysis.to_csv(
    f"{OUTPUT_DIR}/duplicate_class_analysis.csv"
)

duplicate_groups.to_csv(
    f"{OUTPUT_DIR}/duplicate_groups.csv",
    index=False
)

# Fraud-specific analysis
fraud_duplicates = duplicate_groups[
    duplicate_groups["Class"] == 1
]

fraud_extra_copies = int(
    fraud_duplicates["extra_copies"].sum()
)

print("\nFraud duplicate groups:",
      len(fraud_duplicates))

print("Extra fraud occurrences:",
      fraud_extra_copies)

print("\nSample duplicate groups:")
print(duplicate_groups.head(10))

summary = {
    "total_rows": len(df),
    "duplicate_groups": total_duplicate_groups,
    "rows_in_duplicate_groups": total_rows_in_groups,
    "extra_duplicate_occurrences": extra_duplicate_rows,
    "fraud_duplicate_groups": len(fraud_duplicates),
    "fraud_extra_occurrences": fraud_extra_copies
}

with open(
    "reports/eda/duplicate_summary.json",
    "w"
) as file:
    json.dump(summary, file, indent=4)

print("\n========== ANALYSIS COMPLETE ==========")
print(json.dumps(summary, indent=4))
