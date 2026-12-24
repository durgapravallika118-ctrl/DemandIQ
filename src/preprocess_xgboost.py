
import pandas as pd
from pathlib import Path

print("=" * 75)
print("DEMANDIQ - XGBOOST DATA PREPROCESSING")
print("=" * 75)

# --------------------------------------------------
# 1. LOAD CHRONOLOGICAL SPLITS
# --------------------------------------------------

train_path = Path("data/processed/splits/train.parquet")
validation_path = Path("data/processed/splits/validation.parquet")

train = pd.read_parquet(train_path)
validation = pd.read_parquet(validation_path)

train["date"] = pd.to_datetime(train["date"])
validation["date"] = pd.to_datetime(validation["date"])

print("\n1. DATASETS LOADED")
print("-" * 50)
print("Training:", f"{len(train):,}")
print("Validation:", f"{len(validation):,}")

# --------------------------------------------------
# 2. CREATE DATE TREND FEATURE
# --------------------------------------------------

start_date = train["date"].min()

train["days_since_start"] = (
    train["date"] - start_date
).dt.days

validation["days_since_start"] = (
    validation["date"] - start_date
).dt.days

# --------------------------------------------------
# 3. DEFINE MODEL FEATURES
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
    "oil_price_missing",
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
    "days_since_start",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
    "rolling_std_7"
]

feature_columns = (
    categorical_features + numerical_features
)

# --------------------------------------------------
# 4. ALIGN CATEGORICAL FEATURES
# --------------------------------------------------

print("\n2. CATEGORICAL FEATURE ALIGNMENT")
print("-" * 50)

for col in categorical_features:

    train_categories = sorted(
        train[col].dropna().unique().tolist()
    )

    train[col] = pd.Categorical(
        train[col],
        categories=train_categories
    )

    validation[col] = pd.Categorical(
        validation[col],
        categories=train_categories
    )

    unseen = validation[col].isna().sum()

    print(
        f"{col}: {len(train_categories)} categories, "
        f"validation missing/unseen: {unseen:,}"
    )

# --------------------------------------------------
# 5. SELECT MODEL COLUMNS
# --------------------------------------------------

train_model = train[
    feature_columns + [target]
].copy()

validation_model = validation[
    feature_columns + [target]
].copy()

# --------------------------------------------------
# 6. CHECK MISSING VALUES
# --------------------------------------------------

print("\n3. MISSING VALUE CHECK")
print("-" * 50)

print("\nTraining missing values:")
print(
    train_model[feature_columns]
    .isna()
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("\nValidation missing values:")
print(
    validation_model[feature_columns]
    .isna()
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

# --------------------------------------------------
# 7. VERIFY FEATURE TYPES
# --------------------------------------------------

print("\n4. MODEL FEATURE TYPES")
print("-" * 50)

print("Total features:", len(feature_columns))
print("Categorical:", len(categorical_features))
print("Numerical:", len(numerical_features))

# --------------------------------------------------
# 8. VERIFY TARGET
# --------------------------------------------------

print("\n5. TARGET VALIDATION")
print("-" * 50)

print("Training target missing:", train_model[target].isna().sum())
print("Validation target missing:",
      validation_model[target].isna().sum())

print("Training target mean:", round(train_model[target].mean(), 2))
print("Validation target mean:",
      round(validation_model[target].mean(), 2))

# --------------------------------------------------
# 9. SAVE PREPROCESSED DATASETS
# --------------------------------------------------

output_dir = Path("data/processed/xgboost")
output_dir.mkdir(parents=True, exist_ok=True)

train_output = output_dir / "train_model.parquet"
validation_output = output_dir / "validation_model.parquet"

train_model.to_parquet(
    train_output,
    index=False,
    compression="snappy"
)

validation_model.to_parquet(
    validation_output,
    index=False,
    compression="snappy"
)

print("\n6. PREPROCESSED DATASETS SAVED")
print("-" * 50)

print("Training:", train_output)
print("Validation:", validation_output)

# --------------------------------------------------
# 10. FINAL VERIFICATION
# --------------------------------------------------

assert len(train_model) == 2_974_158
assert len(validation_model) == 26_730

assert target not in feature_columns
assert "date" not in feature_columns

assert not train_model[target].isna().any()
assert not validation_model[target].isna().any()

for col in categorical_features:
    assert train_model[col].cat.categories.equals(
        validation_model[col].cat.categories
    )

print("\nFINAL VALIDATION PASSED")
print("Training rows:", f"{len(train_model):,}")
print("Validation rows:", f"{len(validation_model):,}")
print("Feature count:", len(feature_columns))

print("\nXGBOOST PREPROCESSING COMPLETED")
print("=" * 75)
