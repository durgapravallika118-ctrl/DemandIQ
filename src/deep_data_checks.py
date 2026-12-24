from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "raw"

print("=" * 70)
print("DEMANDIQ - DEEP DATA INTEGRITY CHECKS")
print("=" * 70)

# Load datasets
train = pd.read_csv(DATA_DIR / "train.csv", parse_dates=["date"])
test = pd.read_csv(DATA_DIR / "test.csv", parse_dates=["date"])
stores = pd.read_csv(DATA_DIR / "stores.csv")
oil = pd.read_csv(DATA_DIR / "oil.csv", parse_dates=["date"])
holidays = pd.read_csv(
    DATA_DIR / "holidays_events.csv",
    parse_dates=["date"]
)
transactions = pd.read_csv(
    DATA_DIR / "transactions.csv",
    parse_dates=["date"]
)

# 1. Training data key validation
print("\n1. TRAINING DATA KEY CHECKS")

print("Unique IDs:", train["id"].nunique())
print("Total IDs:", len(train))

print(
    "Duplicate date-store-family combinations:",
    train.duplicated(
        subset=["date", "store_nbr", "family"]
    ).sum()
)

print("Unique dates:", train["date"].nunique())
print("Unique stores:", train["store_nbr"].nunique())
print("Unique families:", train["family"].nunique())

# 2. Daily record distribution
print("\n2. DAILY RECORD DISTRIBUTION")

daily_counts = train.groupby("date").size()

print("Minimum records per day:", daily_counts.min())
print("Maximum records per day:", daily_counts.max())
print("Average records per day:", daily_counts.mean())

print("\nDays with fewer records than expected:")
print(daily_counts[daily_counts < 54 * 33])

# 3. Store validation
print("\n3. STORE VALIDATION")

sales_stores = set(train["store_nbr"].unique())
master_stores = set(stores["store_nbr"].unique())

print("Stores in sales but missing from store master:",
      sales_stores - master_stores)

print("Stores in store master but missing from sales:",
      master_stores - sales_stores)

# 4. Test dataset validation
print("\n4. TEST DATA VALIDATION")

print("Test date range:",
      test["date"].min(), "to", test["date"].max())

print("Duplicate test business keys:",
      test.duplicated(
          subset=["date", "store_nbr", "family"]
      ).sum())

print("Training last date:", train["date"].max())
print("Testing first date:", test["date"].min())

print("Training last ID:", train["id"].max())
print("Testing first ID:", test["id"].min())

# 5. Oil data validation
print("\n5. OIL DATA VALIDATION")

print("Missing oil prices:", oil["dcoilwtico"].isna().sum())
print("Duplicate oil dates:", oil["date"].duplicated().sum())
print("Oil date range:", oil["date"].min(), "to", oil["date"].max())

# 6. Holiday data validation
print("\n6. HOLIDAY DATA VALIDATION")

print("Total holiday records:", len(holidays))
print("Unique holiday dates:", holidays["date"].nunique())
print("Dates with multiple holiday records:",
      (holidays.groupby("date").size() > 1).sum())

print("Transferred holiday records:",
      holidays["transferred"].sum())

# 7. Transactions validation
print("\n7. TRANSACTIONS VALIDATION")

print("Transaction records:", len(transactions))
print("Duplicate date-store combinations:",
      transactions.duplicated(
          subset=["date", "store_nbr"]
      ).sum())

print("Transaction date range:",
      transactions["date"].min(), "to",
      transactions["date"].max())

# 8. Sales distribution
print("\n8. SALES DISTRIBUTION")

zero_sales = (train["sales"] == 0).sum()

print("Zero sales:", zero_sales)
print("Zero sales percentage:",
      round(zero_sales / len(train) * 100, 2), "%")

print("Negative sales:", (train["sales"] < 0).sum())
print("Maximum sales:", train["sales"].max())

print("\n" + "=" * 70)
print("DEEP DATA CHECKS COMPLETED")
print("=" * 70)