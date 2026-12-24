
import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 75)
print("DEMANDIQ - MODEL DATASET PREPARATION")
print("=" * 75)

# --------------------------------------------------
# 1. LOAD GOLD DATASET
# --------------------------------------------------

input_path = Path("data/processed/sales_features_gold.parquet")
output_path = Path("data/processed/model_dataset.parquet")

df = pd.read_parquet(input_path)

print("\n1. ORIGINAL DATASET")
print("-" * 50)
print("Rows:", f"{len(df):,}")
print("Columns:", len(df.columns))

# --------------------------------------------------
# 2. CONVERT DATE
# --------------------------------------------------

df["date"] = pd.to_datetime(df["date"], errors="raise")

# --------------------------------------------------
# 3. DEFINE TARGET AND FEATURES
# --------------------------------------------------

target = "total_sales"

categorical_features = [
    "store_nbr",
    "family",
    "city",
    "state",
    "store_type"
]

numerical_features = [
    "total_promotions",
    "oil_price",
    "holiday_event_count",
    "is_holiday",
    "is_event",
    "is_additional",
    "is_transfer",
    "is_bridge",
    "is_work_day",
    "cluster",
    "year",
    "quarter",
    "month",
    "day",
    "day_of_week",
    "week_of_year",
    "is_weekend",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
    "rolling_std_7"
]

selected_features = (
    categorical_features + numerical_features
)

required_columns = ["date", target] + selected_features

df = df[required_columns].copy()

print("\n2. SELECTED FEATURES")
print("-" * 50)
print("Categorical features:", len(categorical_features))
print("Numerical features:", len(numerical_features))
print("Total predictors:", len(selected_features))

# --------------------------------------------------
# 4. MISSING VALUE HANDLING
# --------------------------------------------------

print("\n3. MISSING VALUE ANALYSIS")
print("-" * 50)

missing_before = df[selected_features].isna().sum()

for col, count in missing_before[missing_before > 0].items():
    print(f"{col}: {count:,}")

# Oil price:
# Use a missingness indicator and median imputation.
# This is a provisional model-preparation strategy.
# Median will be learned from training data later.
df["oil_price_missing"] = df["oil_price"].isna().astype("int8")

# Keep original oil_price missing for now.
# Lag/rolling nulls will be handled after chronological splitting.

# --------------------------------------------------
# 5. CATEGORICAL DATA TYPES
# --------------------------------------------------

for col in categorical_features:
    df[col] = df[col].astype("category")

# --------------------------------------------------
# 6. SORT CHRONOLOGICALLY
# --------------------------------------------------

df = df.sort_values(
    ["date", "store_nbr", "family"]
).reset_index(drop=True)

# --------------------------------------------------
# 7. DATA QUALITY CHECKS
# --------------------------------------------------

print("\n4. DATA QUALITY VALIDATION")
print("-" * 50)

print("Duplicate business keys:",
      df.duplicated(
          subset=["date", "store_nbr", "family"]
      ).sum())

print("Missing target values:", df[target].isna().sum())

print("Negative sales:", (df[target] < 0).sum())

print("Date range:",
      df["date"].min().date(),
      "to",
      df["date"].max().date())

# --------------------------------------------------
# 8. FINAL COLUMN LIST
# --------------------------------------------------

print("\n5. FINAL DATASET STRUCTURE")
print("-" * 50)

print("Rows:", f"{len(df):,}")
print("Columns:", len(df.columns))

print("\nColumns:")
for col in df.columns:
    print(col)

# --------------------------------------------------
# 9. SAVE MODEL DATASET
# --------------------------------------------------

output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_parquet(
    output_path,
    index=False,
    compression="snappy"
)

print("\n6. DATASET SAVED")
print("-" * 50)
print("Output:", output_path)
print("File size (MB):",
      round(output_path.stat().st_size / (1024 * 1024), 2))

# --------------------------------------------------
# 10. VERIFY SAVED DATASET
# --------------------------------------------------

check = pd.read_parquet(output_path)

print("\n7. SAVED DATASET VERIFICATION")
print("-" * 50)
print("Rows:", f"{len(check):,}")
print("Columns:", len(check.columns))
print("Target:", target)
print("Target missing:", check[target].isna().sum())

assert len(check) == 3_000_888
assert check[target].isna().sum() == 0
assert check.duplicated(
    subset=["date", "store_nbr", "family"]
).sum() == 0

print("\nMODEL DATASET PREPARATION COMPLETED")
print("=" * 75)
