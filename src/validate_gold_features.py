
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FILE = PROJECT_ROOT / "data/processed/sales_features_gold.parquet"

print("=" * 70)
print("DEMANDIQ - GOLD FEATURE DATA QUALITY VALIDATION")
print("=" * 70)

df = pd.read_parquet(FILE)

# 1. Dataset overview
print("\n1. DATASET OVERVIEW")
print("Rows:", f"{len(df):,}")
print("Columns:", len(df.columns))
print("Date range:", df["date"].min(), "to", df["date"].max())
print("Unique stores:", df["store_nbr"].nunique())
print("Unique families:", df["family"].nunique())

# 2. Missing values
print("\n2. MISSING VALUE ANALYSIS")
missing = df.isnull().sum()
missing = missing[missing > 0]

if missing.empty:
    print("No missing values found.")
else:
    print(missing.to_string())

# 3. Duplicate business keys
print("\n3. DUPLICATE BUSINESS KEY CHECK")
duplicates = df.duplicated(
    subset=["date", "store_nbr", "family"]
).sum()

print("Duplicate records:", f"{duplicates:,}")

# 4. Sales distribution
print("\n4. SALES DISTRIBUTION")
print("Zero sales:", f"{(df['total_sales'] == 0).sum():,}")
print("Negative sales:", f"{(df['total_sales'] < 0).sum():,}")
print("Minimum sales:", df["total_sales"].min())
print("Maximum sales:", df["total_sales"].max())
print("Average sales:", round(df["total_sales"].mean(), 2))

# 5. Historical feature validation
print("\n5. LAG AND ROLLING FEATURE NULLS")

historical_features = [
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
    "rolling_std_7"
]

for column in historical_features:
    print(
        f"{column:25} "
        f"Missing: {df[column].isnull().sum():,}"
    )

# 6. Data type validation
print("\n6. DATA TYPES")
print(df.dtypes.to_string())

print("\nGOLD FEATURE VALIDATION COMPLETED")
