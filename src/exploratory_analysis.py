from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "raw"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("DEMANDIQ - EXPLORATORY DATA ANALYSIS")
print("=" * 70)

# Load training data
train = pd.read_csv(
    DATA_DIR / "train.csv",
    parse_dates=["date"]
)

stores = pd.read_csv(DATA_DIR / "stores.csv")

oil = pd.read_csv(
    DATA_DIR / "oil.csv",
    parse_dates=["date"]
)

holidays = pd.read_csv(
    DATA_DIR / "holidays_events.csv",
    parse_dates=["date"]
)

transactions = pd.read_csv(
    DATA_DIR / "transactions.csv",
    parse_dates=["date"]
)

# 1. Sales by product family
print("\n1. SALES BY PRODUCT FAMILY")

family_sales = (
    train.groupby("family")["sales"]
    .agg(["sum", "mean", "median", "count"])
    .sort_values("sum", ascending=False)
)

print(family_sales)

family_sales.to_csv(
    OUTPUT_DIR / "sales_by_family.csv"
)

# 2. Sales by store
print("\n2. SALES BY STORE")

store_sales = (
    train.groupby("store_nbr")["sales"]
    .agg(["sum", "mean", "count"])
    .sort_values("sum", ascending=False)
)

store_sales = store_sales.merge(
    stores,
    on="store_nbr",
    how="left"
)

print(store_sales.head(10))

store_sales.to_csv(
    OUTPUT_DIR / "sales_by_store.csv",
    index=False
)

# 3. Monthly sales trend
print("\n3. MONTHLY SALES TREND")

train["year_month"] = train["date"].dt.to_period("M").astype(str)

monthly_sales = (
    train.groupby("year_month")["sales"]
    .agg(["sum", "mean"])
    .reset_index()
)

print(monthly_sales.tail(20))

monthly_sales.to_csv(
    OUTPUT_DIR / "monthly_sales.csv",
    index=False
)

# 4. Zero sales analysis
print("\n4. ZERO SALES ANALYSIS")

zero_sales = train[train["sales"] == 0]

zero_by_family = (
    zero_sales.groupby("family")
    .size()
    .rename("zero_sales_records")
    .to_frame()
)

total_by_family = (
    train.groupby("family")
    .size()
    .rename("total_records")
)

zero_by_family = zero_by_family.join(total_by_family)

zero_by_family["zero_sales_percentage"] = (
    zero_by_family["zero_sales_records"]
    / zero_by_family["total_records"] * 100
)

zero_by_family = zero_by_family.sort_values(
    "zero_sales_percentage",
    ascending=False
)

print(zero_by_family)

zero_by_family.to_csv(
    OUTPUT_DIR / "zero_sales_by_family.csv"
)

# 5. Oil missing value analysis
print("\n5. OIL PRICE ANALYSIS")

print("Missing oil prices:", oil["dcoilwtico"].isna().sum())

print("\nMissing oil price dates:")
print(
    oil.loc[
        oil["dcoilwtico"].isna(),
        "date"
    ].to_list()
)

# 6. Holiday analysis
print("\n6. HOLIDAY ANALYSIS")

print("Holiday records by type:")
print(holidays["type"].value_counts())

print("\nHoliday records by locale:")
print(holidays["locale"].value_counts())

print("\nTransferred holiday records:")
print(
    holidays.loc[
        holidays["transferred"],
        ["date", "type", "locale", "description"]
    ].to_string(index=False)
)

# 7. Transaction analysis
print("\n7. TRANSACTION ANALYSIS")

print(transactions["transactions"].describe())

print(
    "\nTransactions per store:",
    transactions.groupby("store_nbr")["transactions"].sum().describe()
)

# 8. Promotion analysis
print("\n8. PROMOTION ANALYSIS")

print("Total promotion units:", train["onpromotion"].sum())

print(
    "Records with promotions:",
    (train["onpromotion"] > 0).sum()
)

print(
    "Percentage of records with promotions:",
    round((train["onpromotion"] > 0).mean() * 100, 2),
    "%"
)

# 9. Overall summary
print("\n9. OVERALL SALES SUMMARY")

print("Total sales:", train["sales"].sum())
print("Average sales:", train["sales"].mean())
print("Median sales:", train["sales"].median())
print("Maximum sales:", train["sales"].max())

print("\n" + "=" * 70)
print("EDA COMPLETED")
print("Reports saved in:", OUTPUT_DIR)
print("=" * 70)