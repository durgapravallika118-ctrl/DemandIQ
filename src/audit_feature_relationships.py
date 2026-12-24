
import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 70)
print("DEMANDIQ - FEATURE RELATIONSHIP AUDIT")
print("=" * 70)

df = pd.read_parquet(
    "data/processed/sales_features_gold.parquet"
)

# 1. DATE VALIDATION
print("\n1. DATE CONVERSION CHECK")
print("-" * 50)

dates = pd.to_datetime(df["date"], errors="coerce")

print("Invalid dates:", dates.isna().sum())
print("Minimum date:", dates.min())
print("Maximum date:", dates.max())

# 2. CHECK SALES STATISTIC RELATIONSHIPS
print("\n2. SALES STATISTIC VS TARGET CHECK")
print("-" * 50)

target = df["total_sales"]

for col in [
    "average_sales",
    "minimum_sales",
    "maximum_sales"
]:
    equal_count = (df[col] == target).sum()
    correlation = df[col].corr(target)

    print(f"\nFeature: {col}")
    print("Exact matches:", f"{equal_count:,}")
    print("Match percentage:",
          f"{equal_count / len(df) * 100:.2f}%")
    print("Correlation:", round(correlation, 6))

# 3. RECORD COUNT
print("\n3. RECORD COUNT CHECK")
print("-" * 50)

print("Unique values:", df["record_count"].unique())
print("Value counts:")
print(df["record_count"].value_counts().head())

# 4. PROMOTION RELATIONSHIP
print("\n4. PROMOTION FEATURE CHECK")
print("-" * 50)

print("\nTotal promotions distribution:")
print(df["total_promotions"].describe())

print("\nHas promotion distribution:")
print(df["has_promotion"].value_counts(dropna=False))

print("\nPromotion cross-tabulation:")
print(pd.crosstab(
    df["has_promotion"],
    df["total_promotions"] > 0,
    rownames=["has_promotion"],
    colnames=["total_promotions > 0"]
))

mismatch = (
    (df["has_promotion"] == 1)
    != (df["total_promotions"] > 0)
).sum()

print("\nPromotion indicator mismatches:", f"{mismatch:,}")

# 5. STORE IDENTIFIER CHECK
print("\n5. STORE IDENTIFIER CHECK")
print("-" * 50)

print("Unique stores:", df["store_nbr"].nunique())
print("Store numbers:", sorted(df["store_nbr"].unique()))

# 6. CATEGORICAL CARDINALITY
print("\n6. CATEGORICAL FEATURE CHECK")
print("-" * 50)

for col in ["family", "city", "state", "store_type"]:
    print(f"{col}: {df[col].nunique()} unique values")

print("\nFEATURE RELATIONSHIP AUDIT COMPLETED")
print("=" * 70)
