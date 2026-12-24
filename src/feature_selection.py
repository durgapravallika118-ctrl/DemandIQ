
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

print("=" * 75)
print("DEMANDIQ - FEATURE SELECTION AND TARGET LEAKAGE ANALYSIS")
print("=" * 75)

# --------------------------------------------------
# 1. LOAD GOLD DATASET
# --------------------------------------------------

file_path = Path("data/processed/sales_features_gold.parquet")

if not file_path.exists():
    raise FileNotFoundError(f"Dataset not found: {file_path}")

df = pd.read_parquet(file_path)

print("\n1. DATASET INFORMATION")
print("-" * 50)
print("Rows:", len(df))
print("Columns:", len(df.columns))

# --------------------------------------------------
# 2. DEFINE TARGET
# --------------------------------------------------

target = "total_sales"

print("\n2. TARGET VARIABLE")
print("-" * 50)
print("Prediction target:", target)
print("Target data type:", df[target].dtype)
print("Target missing values:", df[target].isna().sum())

# --------------------------------------------------
# 3. IDENTIFY IDENTIFIERS
# --------------------------------------------------

identifiers = [
    "date",
    "store_nbr",
    "family"
]

print("\n3. IDENTIFIER COLUMNS")
print("-" * 50)

for col in identifiers:
    print(f"{col}: {df[col].dtype}")

# --------------------------------------------------
# 4. POTENTIAL TARGET LEAKAGE
# --------------------------------------------------

potential_leakage = [
    "average_sales",
    "minimum_sales",
    "maximum_sales",
    "record_count"
]

print("\n4. POTENTIAL TARGET LEAKAGE")
print("-" * 50)

for col in potential_leakage:
    if col in df.columns:
        print(
            f"{col:<25} "
            f"Missing: {df[col].isna().sum():>10,} "
            f"Unique: {df[col].nunique():>10,}"
        )

# --------------------------------------------------
# 5. CANDIDATE FEATURES
# --------------------------------------------------

excluded_columns = (
    [target]
    + potential_leakage
)

candidate_features = [
    col for col in df.columns
    if col not in excluded_columns
]

print("\n5. CANDIDATE FEATURES")
print("-" * 50)
print("Total candidate features:", len(candidate_features))

for col in candidate_features:
    print(col)

# --------------------------------------------------
# 6. NUMERICAL AND CATEGORICAL FEATURES
# --------------------------------------------------

categorical_features = [
    col for col in candidate_features
    if (
        df[col].dtype == "object"
        or str(df[col].dtype) == "str"
        or str(df[col].dtype) == "category"
    )
]

numerical_features = [
    col for col in candidate_features
    if col not in categorical_features
    and col != "date"
]

print("\n6. FEATURE TYPES")
print("-" * 50)

print("\nCategorical features:")
for col in categorical_features:
    print(col)

print("\nNumerical features:")
for col in numerical_features:
    print(col)

print("\nDate feature:")
print("date" if "date" in candidate_features else "Not available")

# --------------------------------------------------
# 7. MISSING VALUES IN CANDIDATE FEATURES
# --------------------------------------------------

print("\n7. MISSING VALUE ANALYSIS")
print("-" * 50)

missing = df[candidate_features].isna().sum()
missing = missing[missing > 0].sort_values(ascending=False)

if len(missing) == 0:
    print("No missing values in candidate features.")
else:
    for col, count in missing.items():
        percentage = count / len(df) * 100
        print(
            f"{col:<25} "
            f"Missing: {count:>10,} "
            f"({percentage:.2f}%)"
        )

# --------------------------------------------------
# 8. FINAL FEATURE REVIEW
# --------------------------------------------------

print("\n8. FEATURE SELECTION SUMMARY")
print("-" * 50)

print("Target:", target)
print("Total original columns:", len(df.columns))
print("Excluded columns:", len(excluded_columns))
print("Candidate features:", len(candidate_features))
print("Categorical features:", len(categorical_features))
print("Numerical features:", len(numerical_features))

print("\nIMPORTANT:")
print("- Target column must not be included in model inputs.")
print("- Potential leakage columns are excluded initially.")
print("- Missing lag values require careful handling.")
print("- Oil price missing values require a separate strategy.")
print("- Feature safety must be verified before model training.")

print("\nFEATURE SELECTION ANALYSIS COMPLETED")
print("=" * 75)
