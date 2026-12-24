
import os
import json
import pandas as pd

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

RAW_PATH = "data/raw/creditcard.csv"

OUTPUT_PATH = (
    "data/processed/creditcard_deduplicated.csv"
)

REPORT_PATH = (
    "reports/eda/cleaning_report.json"
)

os.makedirs("data/processed", exist_ok=True)
os.makedirs("reports/eda", exist_ok=True)


# --------------------------------------------------
# 1. LOAD ORIGINAL DATA
# --------------------------------------------------

print("\n========== DATA CLEANING ==========\n")

df = pd.read_csv(RAW_PATH)

original_rows = len(df)

print("Original rows:", original_rows)


# --------------------------------------------------
# 2. CHECK DUPLICATES
# --------------------------------------------------

duplicate_mask = df.duplicated(keep="first")

duplicate_count = int(duplicate_mask.sum())

print("Duplicate occurrences:", duplicate_count)


# --------------------------------------------------
# 3. REMOVE EXACT DUPLICATES
# --------------------------------------------------

cleaned_df = df.drop_duplicates(
    keep="first"
).copy()

cleaned_rows = len(cleaned_df)

removed_rows = original_rows - cleaned_rows

print("Rows after cleaning:", cleaned_rows)
print("Rows removed:", removed_rows)


# --------------------------------------------------
# 4. VALIDATE CLEANED DATA
# --------------------------------------------------

assert cleaned_df.duplicated().sum() == 0

assert cleaned_df.isnull().sum().sum() == 0

assert cleaned_df["Class"].isin([0, 1]).all()

assert original_rows - cleaned_rows == duplicate_count

print("\nData validation passed.")


# --------------------------------------------------
# 5. CLASS DISTRIBUTION COMPARISON
# --------------------------------------------------

before_distribution = (
    df["Class"].value_counts().sort_index()
)

after_distribution = (
    cleaned_df["Class"].value_counts().sort_index()
)

print("\nClass distribution before cleaning:")
print(before_distribution)

print("\nClass distribution after cleaning:")
print(after_distribution)


# --------------------------------------------------
# 6. SAVE CLEANED DATASET
# --------------------------------------------------

cleaned_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nCleaned dataset saved:", OUTPUT_PATH)


# --------------------------------------------------
# 7. GENERATE CLEANING REPORT
# --------------------------------------------------

report = {
    "original_rows": int(original_rows),
    "cleaned_rows": int(cleaned_rows),
    "removed_rows": int(removed_rows),
    "remaining_duplicates": int(
        cleaned_df.duplicated().sum()
    ),
    "missing_values": int(
        cleaned_df.isnull().sum().sum()
    ),
    "legitimate_before": int(
        before_distribution.loc[0]
    ),
    "fraud_before": int(
        before_distribution.loc[1]
    ),
    "legitimate_after": int(
        after_distribution.loc[0]
    ),
    "fraud_after": int(
        after_distribution.loc[1]
    ),
    "cleaning_policy": (
        "Remove exact duplicate rows, "
        "preserving the first occurrence."
    )
}

with open(REPORT_PATH, "w") as file:
    json.dump(report, file, indent=4)

print("\n========== CLEANING COMPLETE ==========")

print(json.dumps(report, indent=4))
