import json
import numpy as np
import pandas as pd
import xgboost as xgb

from pathlib import Path

print("=" * 80)
print("DEMANDIQ - KAGGLE TEST RECURSIVE FORECAST")
print("=" * 80)

# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models/xgboost")
OUTPUT_DIR = MODEL_DIR / "kaggle_test_forecasts"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_START = "2017-07-19"
HISTORY_END = "2017-08-15"

THRESHOLDS = [0.50, 0.60, 0.70]

CATEGORICAL_COLUMNS = [
    "family", "city", "state", "store_type"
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

# --------------------------------------------------
# 2. LOAD DATA AND MODELS
# --------------------------------------------------

print("\n1. LOADING INPUT DATA")

model_data = pd.read_parquet(
    DATA_DIR / "model_dataset.parquet"
)

test_base = pd.read_parquet(
    DATA_DIR / "test_features_base.parquet"
)

model_data["date"] = pd.to_datetime(model_data["date"])
test_base["date"] = pd.to_datetime(test_base["date"])

history = model_data[
    model_data["date"].between(HISTORY_START, HISTORY_END)
].copy()

print("History:", history.shape)
print("Test base:", test_base.shape)

print("\n2. LOADING FINAL MODELS")

regressor = xgb.XGBRegressor(
    enable_categorical=True,
    tree_method="hist"
)
regressor.load_model(
    MODEL_DIR / "demandiq_final_regressor.json"
)

classifier = xgb.XGBClassifier(
    enable_categorical=True,
    tree_method="hist"
)
classifier.load_model(
    MODEL_DIR / "demandiq_final_zero_classifier.json"
)

print("Regressor loaded")
print("Classifier loaded")

# --------------------------------------------------
# 3. VALIDATE HISTORY AND TEST INPUT
# --------------------------------------------------

print("\n3. VALIDATING INPUTS")

assert len(history) == 49896
assert history["date"].nunique() == 28
assert history.groupby(["store_nbr", "family"]).size().eq(28).all()

assert len(test_base) == 28512
assert test_base["id"].nunique() == 28512
assert test_base["date"].nunique() == 16
assert not test_base.duplicated(
    ["date", "store_nbr", "family"]
).any()

assert test_base[[c for c in FEATURE_COLUMNS[:24] if c != "oil_price"]].notna().all().all()

print("History and test validations passed")

# --------------------------------------------------
# 4. ALIGN CATEGORICAL LEVELS
# --------------------------------------------------

print("\n4. ALIGNING CATEGORICAL FEATURES")

for column in CATEGORICAL_COLUMNS:
    categories = sorted(
        model_data[column].dropna().unique().tolist()
    )

    unknown = set(
        test_base[column].dropna().unique()
    ) - set(categories)

    assert not unknown, (
        f"Unknown categories in {column}: {unknown}"
    )

    history[column] = pd.Categorical(
        history[column],
        categories=categories
    )

    test_base[column] = pd.Categorical(
        test_base[column],
        categories=categories
    )

# --------------------------------------------------
# 5. PREPARE HISTORY BY STORE AND FAMILY
# --------------------------------------------------

def build_history_map(data):
    result = {}

    for key, group in data.groupby(
        ["store_nbr", "family"],
        observed=True
    ):
        group = group.sort_values("date")

        result[key] = group["total_sales"].astype(
            "float64"
        ).tolist()

    assert len(result) == 1782
    assert all(len(values) == 28 for values in result.values())

    return result


# --------------------------------------------------
# 6. RECURSIVE FORECAST FUNCTION
# --------------------------------------------------

def run_recursive_forecast(threshold, test_data, initial_history):

    print(f"\nRUNNING THRESHOLD: {threshold:.2f}")

    histories = {
        key: values.copy()
        for key, values in initial_history.items()
    }

    forecasts = []

    dates = sorted(test_data["date"].unique())

    for step, forecast_date in enumerate(dates, start=1):

        daily = test_data[
            test_data["date"] == forecast_date
        ].copy()

        daily = daily.sort_values(
            ["store_nbr", "family"]
        ).reset_index(drop=True)

        lag_7 = []
        lag_14 = []
        lag_28 = []
        rolling_mean_7 = []
        rolling_mean_28 = []
        rolling_std_7 = []

        for row in daily.itertuples(index=False):

            key = (row.store_nbr, row.family)
            previous = histories[key]

            assert len(previous) >= 28

            last_7 = np.asarray(previous[-7:], dtype="float64")
            last_28 = np.asarray(previous[-28:], dtype="float64")

            lag_7.append(previous[-7])
            lag_14.append(previous[-14])
            lag_28.append(previous[-28])

            rolling_mean_7.append(float(np.mean(last_7)))
            rolling_mean_28.append(float(np.mean(last_28)))

            # Match historical Gold feature convention:
            # sample standard deviation, ddof=1.
            rolling_std_7.append(
                float(np.std(last_7, ddof=1))
            )

        daily["lag_7"] = lag_7
        daily["lag_14"] = lag_14
        daily["lag_28"] = lag_28
        daily["rolling_mean_7"] = rolling_mean_7
        daily["rolling_mean_28"] = rolling_mean_28
        daily["rolling_std_7"] = rolling_std_7

        X_day = daily[FEATURE_COLUMNS].copy()

        raw_predictions = np.maximum(
            regressor.predict(X_day),
            0
        )

        zero_probabilities = classifier.predict_proba(
            X_day
        )[:, 1]

        final_predictions = np.where(
            zero_probabilities >= threshold,
            0.0,
            raw_predictions
        )

        daily["raw_regression_prediction"] = raw_predictions
        daily["zero_probability"] = zero_probabilities
        daily["predicted_unit_sales"] = final_predictions
        daily["threshold"] = threshold

        # Update only this strategy's history with its own predictions.
        for row in daily[
            ["store_nbr", "family", "predicted_unit_sales"]
        ].itertuples(index=False):

            key = (row.store_nbr, row.family)

            histories[key].append(
                float(row.predicted_unit_sales)
            )

        forecasts.append(daily)

        print(
            f"Day {step:02d}/16 | "
            f"{pd.Timestamp(forecast_date).date()} | "
            f"Rows: {len(daily)} | "
            f"Predicted total: {final_predictions.sum():,.2f} | "
            f"Zero predictions: {(final_predictions == 0).sum():,}"
        )

    result = pd.concat(
        forecasts,
        ignore_index=True
    )

    return result


# --------------------------------------------------
# 7. RUN ALL THRESHOLD STRATEGIES
# --------------------------------------------------

print("\n5. RUNNING INDEPENDENT RECURSIVE FORECASTS")

initial_history = build_history_map(history)

all_forecasts = []

for threshold in THRESHOLDS:

    forecast = run_recursive_forecast(
        threshold=threshold,
        test_data=test_base,
        initial_history=initial_history
    )

    all_forecasts.append(forecast)

    strategy_name = f"threshold_{threshold:.2f}"

    forecast.to_parquet(
        OUTPUT_DIR / f"{strategy_name}.parquet",
        index=False
    )

    submission = forecast[
        ["id", "predicted_unit_sales"]
    ].rename(
        columns={
            "predicted_unit_sales": "unit_sales"
        }
    )

    submission.to_csv(
        OUTPUT_DIR / f"submission_{strategy_name}.csv",
        index=False
    )

# --------------------------------------------------
# 8. COMBINE FORECASTS
# --------------------------------------------------

combined = pd.concat(
    all_forecasts,
    ignore_index=True
)

combined.to_parquet(
    OUTPUT_DIR / "all_threshold_forecasts.parquet",
    index=False
)

# --------------------------------------------------
# 9. FORECAST DIAGNOSTICS
# --------------------------------------------------

print("\n6. FORECAST SUMMARY")

summary = combined.groupby("threshold").agg(
    rows=("id", "size"),
    total_predicted_sales=("predicted_unit_sales", "sum"),
    mean_predicted_sales=("predicted_unit_sales", "mean"),
    zero_predictions=(
        "predicted_unit_sales",
        lambda values: int((values == 0).sum())
    ),
    minimum_prediction=("predicted_unit_sales", "min"),
    maximum_prediction=("predicted_unit_sales", "max")
).reset_index()

print(summary.to_string(index=False))

print("\n7. DAILY FORECAST TOTALS")

daily_summary = combined.groupby(
    ["threshold", "date"]
).agg(
    predicted_sales=("predicted_unit_sales", "sum"),
    zero_predictions=(
        "predicted_unit_sales",
        lambda values: int((values == 0).sum())
    )
).reset_index()

print(daily_summary.to_string(index=False))

# --------------------------------------------------
# 10. FINAL OUTPUT VALIDATION
# --------------------------------------------------

print("\n8. FINAL OUTPUT VALIDATION")

for threshold in THRESHOLDS:

    submission_path = (
        OUTPUT_DIR /
        f"submission_threshold_{threshold:.2f}.csv"
    )

    submission = pd.read_csv(submission_path)

    assert len(submission) == 28512
    assert submission["id"].nunique() == 28512
    assert submission["unit_sales"].notna().all()
    assert (submission["unit_sales"] >= 0).all()

    expected_ids = set(test_base["id"])
    actual_ids = set(submission["id"])

    assert expected_ids == actual_ids

    print(
        f"Threshold {threshold:.2f}: "
        f"PASS | Rows={len(submission):,} | "
        f"Total={submission['unit_sales'].sum():,.2f}"
    )

print("\nOUTPUT DIRECTORY:", OUTPUT_DIR)
print("ALL RECURSIVE FORECASTS COMPLETED")
