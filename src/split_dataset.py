
import pandas as pd
from pathlib import Path

print("=" * 75)
print("DEMANDIQ - CHRONOLOGICAL TRAIN-VALIDATION SPLIT")
print("=" * 75)

# --------------------------------------------------
# 1. LOAD MODEL DATASET
# --------------------------------------------------

input_path = Path("data/processed/model_dataset.parquet")

df = pd.read_parquet(input_path)

df["date"] = pd.to_datetime(df["date"])

print("\n1. ORIGINAL DATASET")
print("-" * 50)
print("Total rows:", f"{len(df):,}")
print("Date range:", df["date"].min().date(),
      "to", df["date"].max().date())

# --------------------------------------------------
# 2. DEFINE SPLIT DATES
# --------------------------------------------------

validation_start = pd.Timestamp("2017-08-01")
validation_end = pd.Timestamp("2017-08-15")

# --------------------------------------------------
# 3. CREATE CHRONOLOGICAL SPLIT
# --------------------------------------------------

train_df = df[df["date"] < validation_start].copy()

validation_df = df[
    (df["date"] >= validation_start)
    & (df["date"] <= validation_end)
].copy()

print("\n2. SPLIT SUMMARY")
print("-" * 50)

print("Training rows:", f"{len(train_df):,}")
print("Validation rows:", f"{len(validation_df):,}")

print("\nTraining date range:")
print(train_df["date"].min().date(),
      "to", train_df["date"].max().date())

print("\nValidation date range:")
print(validation_df["date"].min().date(),
      "to", validation_df["date"].max().date())

# --------------------------------------------------
# 4. EXPECTED ROW VALIDATION
# --------------------------------------------------

expected_train_rows = 2_974_158
expected_validation_rows = 26_730

print("\n3. ROW COUNT VALIDATION")
print("-" * 50)

print("Expected training rows:", f"{expected_train_rows:,}")
print("Actual training rows:", f"{len(train_df):,}")

print("Expected validation rows:",
      f"{expected_validation_rows:,}")
print("Actual validation rows:",
      f"{len(validation_df):,}")

assert len(train_df) == expected_train_rows
assert len(validation_df) == expected_validation_rows

# --------------------------------------------------
# 5. CHECK DATE OVERLAP
# --------------------------------------------------

print("\n4. DATE OVERLAP CHECK")
print("-" * 50)

train_dates = set(train_df["date"].unique())
validation_dates = set(validation_df["date"].unique())

overlap = train_dates.intersection(validation_dates)

print("Overlapping dates:", len(overlap))

assert len(overlap) == 0

# --------------------------------------------------
# 6. CHECK STORE-FAMILY COVERAGE
# --------------------------------------------------

print("\n5. STORE-FAMILY COVERAGE")
print("-" * 50)

train_series = train_df.groupby(
    ["store_nbr", "family"],
    observed=True
).ngroups

validation_series = validation_df.groupby(
    ["store_nbr", "family"],
    observed=True
).ngroups

print("Training store-family series:", train_series)
print("Validation store-family series:", validation_series)

assert train_series == 54 * 33
assert validation_series == 54 * 33

# --------------------------------------------------
# 7. CHECK DAILY VALIDATION COVERAGE
# --------------------------------------------------

print("\n6. DAILY VALIDATION COVERAGE")
print("-" * 50)

daily_counts = validation_df.groupby("date").size()

print(daily_counts.to_string())

assert len(daily_counts) == 15
assert (daily_counts == 1782).all()

# --------------------------------------------------
# 8. CHECK HISTORICAL FEATURE NULLS
# --------------------------------------------------

print("\n7. MISSING HISTORICAL FEATURES")
print("-" * 50)

historical_features = [
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
    "rolling_std_7"
]

print("\nTraining missing values:")
print(train_df[historical_features].isna().sum())

print("\nValidation missing values:")
print(validation_df[historical_features].isna().sum())

# --------------------------------------------------
# 9. SAVE SPLIT DATASETS
# --------------------------------------------------

output_dir = Path("data/processed/splits")
output_dir.mkdir(parents=True, exist_ok=True)

train_path = output_dir / "train.parquet"
validation_path = output_dir / "validation.parquet"

train_df.to_parquet(
    train_path,
    index=False,
    compression="snappy"
)

validation_df.to_parquet(
    validation_path,
    index=False,
    compression="snappy"
)

print("\n8. DATASETS SAVED")
print("-" * 50)

print("Training:", train_path)
print("Validation:", validation_path)

# --------------------------------------------------
# 10. VERIFY SAVED DATASETS
# --------------------------------------------------

saved_train = pd.read_parquet(train_path)
saved_validation = pd.read_parquet(validation_path)

assert len(saved_train) == expected_train_rows
assert len(saved_validation) == expected_validation_rows

print("\nSaved training rows:", f"{len(saved_train):,}")
print("Saved validation rows:",
      f"{len(saved_validation):,}")

print("\nCHRONOLOGICAL SPLIT COMPLETED")
print("=" * 75)
