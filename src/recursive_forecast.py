import numpy as np
import pandas as pd
import xgboost as xgb
from pathlib import Path

print("=" * 70)
print("DEMANDIQ - RECURSIVE 15-DAY SALES FORECAST")
print("=" * 70)

# ---------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------

DATA_PATH = Path("data/processed/model_dataset.parquet")
TRAIN_PATH = Path("data/processed/xgboost/train_model.parquet")
MODEL_PATH = Path("models/xgboost/demandiq_xgboost.json")
OUTPUT_PATH = Path(
    "models/xgboost/recursive_forecast_with_promotions_2017-08-01_to_2017-08-15.parquet"
)

CATEGORICAL_COLUMNS = [
    "store_nbr", "family", "city", "state", "store_type"
]

FEATURE_COLUMNS = [
    "store_nbr", "family", "city", "state", "store_type",
    "total_promotions", "oil_price", "oil_price_missing",
    "holiday_event_count", "is_holiday", "is_event",
    "is_additional", "is_transfer", "is_bridge", "is_work_day",
    "cluster", "year", "quarter", "month", "day",
    "day_of_week", "week_of_year", "is_weekend",
    "days_since_start", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_28", "rolling_std_7"
]

START_DATE = pd.Timestamp("2017-08-01")
END_DATE = pd.Timestamp("2017-08-15")
HISTORY_START = pd.Timestamp("2017-07-04")
CUTOFF_DATE = pd.Timestamp("2017-07-31")

LAST_KNOWN_OIL_PRICE = 50.21

# ---------------------------------------------------------
# 2. LOAD DATA AND MODEL
# ---------------------------------------------------------

print("\n1. LOADING DATA")

data = pd.read_parquet(DATA_PATH)
data["date"] = pd.to_datetime(data["date"])

train = pd.read_parquet(TRAIN_PATH)

model = xgb.XGBRegressor()
model.load_model(str(MODEL_PATH))

print("Dataset rows:", len(data))
print("Training rows:", len(train))
print("Model loaded successfully.")

# Verify feature schema
if len(FEATURE_COLUMNS) != 30:
    raise ValueError("Expected exactly 30 model features.")

# Recreate the exact training categories
category_values = {
    col: sorted(train[col].astype(str).unique().tolist())
    for col in CATEGORICAL_COLUMNS
}

# ---------------------------------------------------------
# 3. PREPARE HISTORICAL SALES
# ---------------------------------------------------------

print("\n2. PREPARING HISTORICAL SALES")

history_df = data[
    (data["date"] >= HISTORY_START) &
    (data["date"] <= CUTOFF_DATE)
][["date", "store_nbr", "family", "total_sales"]].copy()

history_df = history_df.sort_values(
    ["store_nbr", "family", "date"]
)

histories = {}

for (store, family), group in history_df.groupby(
    ["store_nbr", "family"], observed=True
):
    key = (str(store), str(family))
    histories[key] = group["total_sales"].astype(float).tolist()

print("Historical records:", len(history_df))
print("Store-family combinations:", len(histories))

if len(histories) != 1782:
    raise ValueError("Expected 1,782 store-family combinations.")

if any(len(values) != 28 for values in histories.values()):
    raise ValueError("Every combination must have exactly 28 history records.")

# ---------------------------------------------------------
# 4. PREPARE FUTURE CALENDAR AND STORE INFORMATION
# ---------------------------------------------------------

print("\n3. PREPARING FUTURE FEATURES")

future = data[
    (data["date"] >= START_DATE) &
    (data["date"] <= END_DATE)
].copy()

if future["date"].nunique() != 15:
    raise ValueError("Expected 15 forecast dates.")

if len(future) != 26730:
    raise ValueError(f"Expected 26,730 future rows; found {len(future)}.")

if future.duplicated(["date", "store_nbr", "family"]).any():
    raise ValueError("Duplicate future store-family-date records found.")

# Keep calendar and known store information only.
# Do not use future actual sales or future derived lag features.
future["days_since_start"] = (future["date"] - pd.Timestamp("2013-01-01")).dt.days

future_columns = [
    "date", "store_nbr", "family", "city", "state", "store_type",
    "total_promotions",
    "holiday_event_count", "is_holiday", "is_event",
    "is_additional", "is_transfer", "is_bridge", "is_work_day",
    "cluster", "year", "quarter", "month", "day",
    "day_of_week", "week_of_year", "is_weekend", "days_since_start"
]

future = future[future_columns].copy()

# Explicit assumptions for unknown future business inputs.
future["oil_price"] = LAST_KNOWN_OIL_PRICE
future["oil_price_missing"] = 0

future = future.sort_values(
    ["date", "store_nbr", "family"]
)

# ---------------------------------------------------------
# 5. RECURSIVE FORECASTING
# ---------------------------------------------------------

print("\n4. GENERATING RECURSIVE FORECASTS")

all_predictions = []

for forecast_date in sorted(future["date"].unique()):

    day_meta = future[future["date"] == forecast_date]
    feature_records = []

    for row in day_meta.to_dict(orient="records"):

        key = (str(row["store_nbr"]), str(row["family"]))

        if key not in histories:
            raise ValueError(f"Missing historical data for {key}")

        previous_sales = histories[key]

        # Features use only past actuals and previous predictions.
        recent_7 = np.asarray(previous_sales[-7:], dtype=float)
        recent_28 = np.asarray(previous_sales[-28:], dtype=float)

        record = row.copy()

        record["lag_7"] = previous_sales[-7]
        record["lag_14"] = previous_sales[-14]
        record["lag_28"] = previous_sales[-28]

        record["rolling_mean_7"] = float(np.mean(recent_7))
        record["rolling_mean_28"] = float(np.mean(recent_28))
        record["rolling_std_7"] = float(np.std(recent_7, ddof=1))

        feature_records.append(record)

    X_day = pd.DataFrame(feature_records)[FEATURE_COLUMNS].copy()

    # Match the exact categorical definitions used in training.
    for col in CATEGORICAL_COLUMNS:
        X_day[col] = pd.Categorical(
            X_day[col].astype(str),
            categories=category_values[col]
        )

    if X_day.isnull().any().any():
        null_counts = X_day.isnull().sum()
        raise ValueError(
            f"Unexpected missing model inputs:\n{null_counts[null_counts > 0]}"
        )

    # Predict one day at a time.
    predictions = model.predict(X_day)
    predictions = np.clip(predictions, 0, None)

    day_results = day_meta[
        ["date", "store_nbr", "family"]
    ].copy()

    day_results["predicted_sales"] = predictions

    all_predictions.append(day_results)

    # Append today's predictions to history for the next day.
    for store, family, prediction in zip(
        day_results["store_nbr"],
        day_results["family"],
        predictions
    ):
        key = (str(store), str(family))
        histories[key].append(float(prediction))

    print(
        f"{pd.Timestamp(forecast_date).date()} | "
        f"Predictions: {len(predictions):,} | "
        f"Average sales: {np.mean(predictions):.2f}"
    )

# ---------------------------------------------------------
# 6. SAVE AND VALIDATE RESULTS
# ---------------------------------------------------------

print("\n5. SAVING FORECAST RESULTS")

forecast = pd.concat(all_predictions, ignore_index=True)

forecast = forecast.sort_values(
    ["date", "store_nbr", "family"]
).reset_index(drop=True)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
forecast.to_parquet(OUTPUT_PATH, index=False)

print("\n" + "=" * 70)
print("RECURSIVE FORECAST SUMMARY")
print("=" * 70)

print("Forecast rows:", len(forecast))
print("Forecast dates:", forecast["date"].nunique())
print("Unique stores:", forecast["store_nbr"].nunique())
print("Unique families:", forecast["family"].nunique())
print("Average predicted sales:", round(forecast["predicted_sales"].mean(), 2))
print("Minimum predicted sales:", round(forecast["predicted_sales"].min(), 2))
print("Maximum predicted sales:", round(forecast["predicted_sales"].max(), 2))
print("Total predicted sales:", round(forecast["predicted_sales"].sum(), 2))
print("Missing predictions:", forecast["predicted_sales"].isna().sum())
print("Negative predictions:", (forecast["predicted_sales"] < 0).sum())
print("Duplicate records:", forecast.duplicated(
    ["date", "store_nbr", "family"]
).sum())

print("\nSaved to:", OUTPUT_PATH)
print("\nRECURSIVE FORECAST COMPLETED")
