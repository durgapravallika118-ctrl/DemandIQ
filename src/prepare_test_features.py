import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 75)
print("DEMANDIQ - TEST FEATURE PREPARATION")
print("=" * 75)

RAW = Path("data/raw")
PROCESSED = Path("data/processed")
PROCESSED.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 1. LOAD INPUT DATA
# --------------------------------------------------

test = pd.read_csv(RAW / "test.csv")
stores = pd.read_csv(RAW / "stores.csv")
holidays = pd.read_csv(RAW / "holidays_events.csv")
oil = pd.read_csv(RAW / "oil.csv")
model = pd.read_parquet(PROCESSED / "model_dataset.parquet")

test["date"] = pd.to_datetime(test["date"])
holidays["date"] = pd.to_datetime(holidays["date"])
oil["date"] = pd.to_datetime(oil["date"])

print("\n1. INPUT DATA")
print("Test:", test.shape)
print("Stores:", stores.shape)
print("Holidays:", holidays.shape)
print("Oil:", oil.shape)

# --------------------------------------------------
# 2. PROMOTION FEATURE
# --------------------------------------------------

df = test.rename(columns={"onpromotion": "total_promotions"}).copy()

# --------------------------------------------------
# 3. STORE METADATA
# --------------------------------------------------

stores = stores.rename(columns={"type": "store_type"})

df = df.merge(
    stores[["store_nbr", "city", "state", "store_type", "cluster"]],
    on="store_nbr",
    how="left",
    validate="many_to_one"
)

# --------------------------------------------------
# 4. CALENDAR FEATURES
# --------------------------------------------------

df["year"] = df["date"].dt.year
df["quarter"] = df["date"].dt.quarter
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day

# Gold convention: Sunday=1, Monday=2, ..., Saturday=7
df["day_of_week"] = (df["date"].dt.day_of_week + 1) % 7 + 1

df["week_of_year"] = df["date"].dt.isocalendar().week.astype("int16")
df["is_weekend"] = df["date"].dt.day_of_week.isin([5, 6]).astype("int8")

origin = pd.Timestamp("2013-01-01")
df["days_since_start"] = (df["date"] - origin).dt.days

# --------------------------------------------------
# 5. HOLIDAY AND EVENT FEATURES
# --------------------------------------------------

holiday_counts = holidays.groupby("date").size().rename(
    "holiday_event_count"
)

df = df.merge(
    holiday_counts,
    on="date",
    how="left",
    validate="many_to_one"
)

df["holiday_event_count"] = (
    df["holiday_event_count"].fillna(0).astype("int16")
)

type_to_column = {
    "Holiday": "is_holiday",
    "Event": "is_event",
    "Additional": "is_additional",
    "Transfer": "is_transfer",
    "Bridge": "is_bridge",
    "Work Day": "is_work_day",
}

for event_type, column in type_to_column.items():
    event_dates = set(
        holidays.loc[holidays["type"] == event_type, "date"]
    )
    df[column] = df["date"].isin(event_dates).astype("int8")

# --------------------------------------------------
# 6. OIL PRICE FEATURE
# --------------------------------------------------

oil = oil.sort_values("date").drop_duplicates("date")
oil_series = oil.set_index("date")["dcoilwtico"]

# Interpolate only on actual oil observation dates.
# Do not create weekend dates.
oil_series = oil_series.interpolate(
    method="time",
    limit_direction="both"
)

df["oil_price"] = df["date"].map(oil_series)
df["oil_price_missing"] = df["oil_price"].isna().astype("int8")

# --------------------------------------------------
# 7. VALIDATE BASE FEATURES
# --------------------------------------------------

required = [
    "id", "date", "store_nbr", "family",
    "city", "state", "store_type", "cluster",
    "total_promotions", "oil_price", "oil_price_missing",
    "holiday_event_count", "is_holiday", "is_event",
    "is_additional", "is_transfer", "is_bridge",
    "is_work_day", "year", "quarter", "month", "day",
    "day_of_week", "week_of_year", "is_weekend",
    "days_since_start"
]

missing_columns = sorted(set(required) - set(df.columns))

assert not missing_columns, f"Missing columns: {missing_columns}"
assert len(df) == 28512, f"Unexpected row count: {len(df)}"
assert df["id"].nunique() == len(df), "Duplicate IDs found"
assert not df.duplicated(["date", "store_nbr", "family"]).any()
assert df["city"].notna().all()
assert df["state"].notna().all()
assert df["store_type"].notna().all()
assert df["cluster"].notna().all()
assert df["total_promotions"].notna().all()

# --------------------------------------------------
# 8. ALIGN CATEGORICAL FEATURES WITH TRAINING DATA
# --------------------------------------------------

categorical_columns = [
    "store_nbr", "family", "city", "state", "store_type"
]

for column in categorical_columns:
    categories = sorted(model[column].dropna().unique().tolist())

    unknown = set(df[column].dropna().unique()) - set(categories)
    assert not unknown, f"Unknown categories in {column}: {unknown}"

    df[column] = pd.Categorical(
        df[column],
        categories=categories
    )

# --------------------------------------------------
# 9. SAVE TEST BASE FEATURES
# --------------------------------------------------

output_path = PROCESSED / "test_features_base.parquet"

df = df.sort_values(
    ["date", "store_nbr", "family"]
).reset_index(drop=True)

df.to_parquet(output_path, index=False)

print("\n2. TEST FEATURE SUMMARY")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("Date range:", df["date"].min().date(), "to", df["date"].max().date())
print("Unique stores:", df["store_nbr"].nunique())
print("Unique families:", df["family"].nunique())
print("Missing oil prices:", df["oil_price"].isna().sum())
print("Missing store metadata:", df["city"].isna().sum())
print("August 24 holiday rows:", (df["is_holiday"] == 1).sum())

print("\n3. DAILY PROMOTION AND OIL CHECK")
print(
    df.groupby("date").agg(
        rows=("id", "size"),
        promotions=("total_promotions", "sum"),
        oil_price=("oil_price", "first"),
        holiday=("is_holiday", "first")
    ).to_string()
)

print("\n4. OUTPUT")
print("Saved:", output_path)
print("Shape:", df.shape)
print("\nTEST BASE FEATURE PREPARATION COMPLETED")
