import numpy as np
import pandas as pd
import xgboost as xgb

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

print("=" * 75)
print("DEMANDIQ - TWO-STAGE RECURSIVE FORECAST")
print("=" * 75)

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATA_PATH = Path("data/processed/model_dataset.parquet")
TRAIN_PATH = Path("data/processed/xgboost/train_model.parquet")

REGRESSOR_PATH = Path("models/xgboost/demandiq_xgboost.json")
CLASSIFIER_PATH = Path(
    "models/xgboost/demandiq_zero_sales_classifier.json"
)

OUTPUT_PATH = Path(
    "models/xgboost/two_stage_recursive_forecast_2017-08-01_to_2017-08-15.parquet"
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

THRESHOLDS = [0.50, 0.60, 0.70]

START_DATE = pd.Timestamp("2017-08-01")
END_DATE = pd.Timestamp("2017-08-15")
HISTORY_START = pd.Timestamp("2017-07-04")
CUTOFF_DATE = pd.Timestamp("2017-07-31")

LAST_KNOWN_OIL_PRICE = 50.21

# --------------------------------------------------
# 2. LOAD DATA AND MODELS
# --------------------------------------------------

print("\n1. LOADING DATA AND MODELS")

data = pd.read_parquet(DATA_PATH)
data["date"] = pd.to_datetime(data["date"])

train = pd.read_parquet(TRAIN_PATH)

regressor = xgb.XGBRegressor()
regressor.load_model(str(REGRESSOR_PATH))

classifier = xgb.XGBClassifier()
classifier.load_model(str(CLASSIFIER_PATH))

print("Dataset rows:", f"{len(data):,}")
print("Training rows:", f"{len(train):,}")
print("Regressor loaded.")
print("Zero-sales classifier loaded.")

if len(FEATURE_COLUMNS) != 30:
    raise ValueError("Expected exactly 30 features.")

category_values = {
    col: sorted(train[col].astype(str).unique().tolist())
    for col in CATEGORICAL_COLUMNS
}

# --------------------------------------------------
# 3. PREPARE HISTORICAL SALES
# --------------------------------------------------

print("\n2. PREPARING HISTORICAL SALES")

history_df = data[
    (data["date"] >= HISTORY_START) &
    (data["date"] <= CUTOFF_DATE)
][["date", "store_nbr", "family", "total_sales"]].copy()

history_df = history_df.sort_values(
    ["store_nbr", "family", "date"]
)

initial_histories = {}

for (store, family), group in history_df.groupby(
    ["store_nbr", "family"], observed=True
):
    initial_histories[(str(store), str(family))] = (
        group["total_sales"].astype(float).tolist()
    )

if len(initial_histories) != 1782:
    raise ValueError("Expected 1,782 store-family combinations.")

if any(len(v) != 28 for v in initial_histories.values()):
    raise ValueError("Every combination must have 28 history records.")

print("Historical records:", f"{len(history_df):,}")
print("Store-family combinations:", len(initial_histories))

# --------------------------------------------------
# 4. PREPARE FUTURE INPUTS
# --------------------------------------------------

print("\n3. PREPARING FUTURE INPUTS")

future = data[
    (data["date"] >= START_DATE) &
    (data["date"] <= END_DATE)
].copy()

if future["date"].nunique() != 15 or len(future) != 26730:
    raise ValueError("Unexpected future validation dimensions.")

if future.duplicated(["date", "store_nbr", "family"]).any():
    raise ValueError("Duplicate future records found.")

# Actual sales are deliberately excluded from model inputs.
# They are retained separately for evaluation only.
actuals = future[
    ["date", "store_nbr", "family", "total_sales"]
].copy()

future["days_since_start"] = (
    future["date"] - pd.Timestamp("2013-01-01")
).dt.days

future_columns = [
    "date", "store_nbr", "family", "city", "state", "store_type",
    "total_promotions",
    "holiday_event_count", "is_holiday", "is_event",
    "is_additional", "is_transfer", "is_bridge", "is_work_day",
    "cluster", "year", "quarter", "month", "day",
    "day_of_week", "week_of_year", "is_weekend", "days_since_start"
]

future = future[future_columns].copy()

future["oil_price"] = LAST_KNOWN_OIL_PRICE
future["oil_price_missing"] = 0

future = future.sort_values(
    ["date", "store_nbr", "family"]
)

# --------------------------------------------------
# 5. RUN INDEPENDENT RECURSIVE STRATEGIES
# --------------------------------------------------

print("\n4. RUNNING RECURSIVE FORECASTS")

strategies = ["baseline"] + [
    f"threshold_{t:.2f}" for t in THRESHOLDS
]

all_results = []

for strategy in strategies:

    print("\nStrategy:", strategy)

    # Every strategy starts from identical actual history.
    histories = {
        key: values.copy()
        for key, values in initial_histories.items()
    }

    threshold = None

    if strategy != "baseline":
        threshold = float(strategy.split("_")[1])

    strategy_results = []

    for forecast_date in sorted(future["date"].unique()):

        day_meta = future[
            future["date"] == forecast_date
        ]

        feature_records = []

        for row in day_meta.to_dict(orient="records"):

            key = (str(row["store_nbr"]), str(row["family"]))

            if key not in histories:
                raise ValueError(f"Missing history for {key}")

            previous_sales = histories[key]

            recent_7 = np.asarray(
                previous_sales[-7:], dtype=float
            )

            recent_28 = np.asarray(
                previous_sales[-28:], dtype=float
            )

            record = row.copy()

            record["lag_7"] = previous_sales[-7]
            record["lag_14"] = previous_sales[-14]
            record["lag_28"] = previous_sales[-28]

            record["rolling_mean_7"] = float(
                np.mean(recent_7)
            )

            record["rolling_mean_28"] = float(
                np.mean(recent_28)
            )

            record["rolling_std_7"] = float(
                np.std(recent_7, ddof=1)
            )

            feature_records.append(record)

        X_day = pd.DataFrame(
            feature_records
        )[FEATURE_COLUMNS].copy()

        for col in CATEGORICAL_COLUMNS:
            X_day[col] = pd.Categorical(
                X_day[col].astype(str),
                categories=category_values[col]
            )

        if X_day.isnull().any().any():
            raise ValueError(
                "Missing model inputs detected:\n"
                + str(X_day.isnull().sum()[
                    X_day.isnull().sum() > 0
                ])
            )

        # Regression prediction
        raw_predictions = np.clip(
            regressor.predict(X_day), 0, None
        )

        # Baseline or classifier-gated prediction
        if strategy == "baseline":

            final_predictions = raw_predictions
            zero_probabilities = np.full(
                len(raw_predictions), np.nan
            )

        else:

            zero_probabilities = classifier.predict_proba(
                X_day
            )[:, 1]

            predicted_zero = (
                zero_probabilities >= threshold
            )

            final_predictions = np.where(
                predicted_zero,
                0.0,
                raw_predictions
            )

        day_results = day_meta[
            ["date", "store_nbr", "family"]
        ].copy()

        day_results["strategy"] = strategy
        day_results["raw_regression_prediction"] = raw_predictions
        day_results["probability_zero"] = zero_probabilities
        day_results["predicted_sales"] = final_predictions

        strategy_results.append(day_results)

        # Update this strategy's history using its own predictions.
        for store, family, prediction in zip(
            day_results["store_nbr"],
            day_results["family"],
            final_predictions
        ):
            key = (str(store), str(family))
            histories[key].append(float(prediction))

        print(
            f"{pd.Timestamp(forecast_date).date()} | "
            f"Average forecast: {np.mean(final_predictions):.2f}"
        )

    all_results.append(
        pd.concat(strategy_results, ignore_index=True)
    )

# --------------------------------------------------
# 6. EVALUATE ALL STRATEGIES
# --------------------------------------------------

print("\n5. EVALUATING RECURSIVE FORECASTS")

forecast = pd.concat(all_results, ignore_index=True)

forecast = forecast.merge(
    actuals,
    on=["date", "store_nbr", "family"],
    how="left",
    validate="many_to_one"
)

if forecast["total_sales"].isna().any():
    raise ValueError("Missing actual sales after evaluation merge.")

summary = []

for strategy, group in forecast.groupby("strategy"):

    actual = group["total_sales"].to_numpy()
    predicted = group["predicted_sales"].to_numpy()

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    rmsle = np.sqrt(
        np.mean(
            (
                np.log1p(actual)
                - np.log1p(predicted)
            ) ** 2
        )
    )

    wape = (
        np.abs(actual - predicted).sum()
        / np.abs(actual).sum()
    ) * 100

    bias = np.mean(predicted - actual)

    summary.append({
        "strategy": strategy,
        "MAE": mae,
        "RMSE": rmse,
        "RMSLE": rmsle,
        "WAPE_pct": wape,
        "bias": bias,
        "total_predicted": predicted.sum(),
        "total_actual": actual.sum(),
        "zero_predictions": int((predicted == 0).sum())
    })

summary_df = pd.DataFrame(summary)

print("\nRECURSIVE FORECAST COMPARISON")
print("-" * 110)
print(summary_df.round(4).to_string(index=False))

# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

forecast.to_parquet(
    OUTPUT_PATH,
    index=False,
    compression="snappy"
)

summary_path = Path(
    "models/xgboost/two_stage_recursive_metrics.csv"
)

summary_df.to_csv(summary_path, index=False)

print("\nSaved forecast:", OUTPUT_PATH)
print("Saved metrics:", summary_path)

print("\nTWO-STAGE RECURSIVE FORECAST COMPLETED")
print("=" * 75)
PY