import json
import time
import numpy as np
import pandas as pd
import xgboost as xgb

from pathlib import Path

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


print("=" * 80)
print("DEMANDIQ - MULTI-WINDOW RECURSIVE BACKTESTING")
print("=" * 80)


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

DATA_PATH = Path("data/processed/model_dataset.parquet")

OUTPUT_DIR = Path("models/xgboost/multi_window_backtest")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "total_sales"

CATEGORICAL_FEATURES = [
    "store_nbr",
    "family",
    "city",
    "state",
    "store_type"
]

FEATURE_COLUMNS = [
    "store_nbr",
    "family",
    "city",
    "state",
    "store_type",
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

THRESHOLDS = [0.50, 0.60, 0.70]

DATE_ORIGIN = pd.Timestamp("2013-01-01")


# --------------------------------------------------
# 2. DEFINE BACKTEST WINDOWS
# --------------------------------------------------

WINDOWS = [
    {
        "name": "April",
        "cutoff": "2017-03-31",
        "validation_start": "2017-03-17",
        "validation_end": "2017-03-31",
        "forecast_start": "2017-04-01",
        "forecast_end": "2017-04-15"
    },
    {
        "name": "May",
        "cutoff": "2017-04-30",
        "validation_start": "2017-04-16",
        "validation_end": "2017-04-30",
        "forecast_start": "2017-05-01",
        "forecast_end": "2017-05-15"
    },
    {
        "name": "June",
        "cutoff": "2017-05-31",
        "validation_start": "2017-05-17",
        "validation_end": "2017-05-31",
        "forecast_start": "2017-06-01",
        "forecast_end": "2017-06-15"
    },
    {
        "name": "July",
        "cutoff": "2017-06-30",
        "validation_start": "2017-06-16",
        "validation_end": "2017-06-30",
        "forecast_start": "2017-07-01",
        "forecast_end": "2017-07-15"
    },
    {
        "name": "August",
        "cutoff": "2017-07-31",
        "validation_start": "2017-07-17",
        "validation_end": "2017-07-31",
        "forecast_start": "2017-08-01",
        "forecast_end": "2017-08-15"
    }
]


# --------------------------------------------------
# 3. MODEL CONFIGURATIONS
# --------------------------------------------------

REGRESSOR_PARAMS = {
    "objective": "reg:squarederror",
    "eval_metric": "mae",
    "tree_method": "hist",
    "enable_categorical": True,
    "n_estimators": 500,
    "max_depth": 8,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": 2,
    "early_stopping_rounds": 30
}

CLASSIFIER_BASE_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "tree_method": "hist",
    "enable_categorical": True,
    "n_estimators": 500,
    "max_depth": 8,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": 2,
    "early_stopping_rounds": 30
}


print("\nCONFIGURATION LOADED")
print("Forecast windows:", len(WINDOWS))
print("Features:", len(FEATURE_COLUMNS))
print("Thresholds:", THRESHOLDS)
print("Output directory:", OUTPUT_DIR)

# --------------------------------------------------
# 4. LOAD AND PREPARE DATA
# --------------------------------------------------

def load_data():

    print("\nLOADING MODEL DATASET")

    df = pd.read_parquet(DATA_PATH)

    df["date"] = pd.to_datetime(df["date"])

    df["days_since_start"] = (
        df["date"] - DATE_ORIGIN
    ).dt.days

    df = df.sort_values(
        ["date", "store_nbr", "family"]
    ).reset_index(drop=True)

    print("Dataset shape:", df.shape)
    print("Date range:", df["date"].min().date(),
          "to", df["date"].max().date())

    return df


# --------------------------------------------------
# 5. RESTORE CATEGORICAL FEATURES
# --------------------------------------------------

def prepare_features(train_df, validation_df):

    X_train = train_df[FEATURE_COLUMNS].copy()
    X_val = validation_df[FEATURE_COLUMNS].copy()

    category_values = {}

    for col in CATEGORICAL_FEATURES:

        categories = sorted(
            train_df[col].astype(str).unique().tolist()
        )

        category_values[col] = categories

        X_train[col] = pd.Categorical(
            train_df[col].astype(str),
            categories=categories
        )

        X_val[col] = pd.Categorical(
            validation_df[col].astype(str),
            categories=categories
        )

    return X_train, X_val, category_values


# --------------------------------------------------
# 6. PREPARE ONE WINDOW'S TRAINING DATA
# --------------------------------------------------

def prepare_window_training(df, window):

    validation_start = pd.Timestamp(
        window["validation_start"]
    )

    validation_end = pd.Timestamp(
        window["validation_end"]
    )

    train_df = df[
        df["date"] < validation_start
    ].copy()

    validation_df = df[
        (df["date"] >= validation_start)
        & (df["date"] <= validation_end)
    ].copy()

    print("\nTRAINING DATA SUMMARY")
    print("-" * 60)

    print("Window:", window["name"])

    print(
        "Training dates:",
        train_df["date"].min().date(),
        "to",
        train_df["date"].max().date()
    )

    print(
        "Early-stopping dates:",
        validation_df["date"].min().date(),
        "to",
        validation_df["date"].max().date()
    )

    print("Training rows:", f"{len(train_df):,}")
    print("Validation rows:", f"{len(validation_df):,}")

    assert len(validation_df) == 26_730

    assert train_df["date"].max() < validation_start

    assert validation_df["date"].min() == validation_start
    assert validation_df["date"].max() == validation_end

    daily_counts = validation_df.groupby("date").size()

    assert len(daily_counts) == 15
    assert (daily_counts == 1782).all()

    return train_df, validation_df


# --------------------------------------------------
# 7. TRAINING FEATURE PREPARATION
# --------------------------------------------------

def build_training_features(train_df, validation_df):

    X_train, X_val, category_values = prepare_features(
        train_df,
        validation_df
    )

    y_reg_train = train_df[TARGET].astype("float32")
    y_reg_val = validation_df[TARGET].astype("float32")

    y_cls_train = (
        train_df[TARGET] == 0
    ).astype("int8")

    y_cls_val = (
        validation_df[TARGET] == 0
    ).astype("int8")

    assert list(X_train.columns) == FEATURE_COLUMNS
    assert list(X_val.columns) == FEATURE_COLUMNS

    assert not y_reg_train.isna().any()
    assert not y_reg_val.isna().any()

    zero_count = int(y_cls_train.sum())
    positive_count = int((y_cls_train == 0).sum())

    assert zero_count > 0

    scale_pos_weight = (
        positive_count / zero_count
    )

    print("\nCLASS BALANCE")
    print("-" * 60)

    print("Training zero-sales:", f"{zero_count:,}")
    print("Training positive-sales:", f"{positive_count:,}")

    print(
        "Scale positive weight:",
        round(scale_pos_weight, 4)
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "y_reg_train": y_reg_train,
        "y_reg_val": y_reg_val,
        "y_cls_train": y_cls_train,
        "y_cls_val": y_cls_val,
        "category_values": category_values,
        "scale_pos_weight": scale_pos_weight
    }


# --------------------------------------------------
# 8. TRAIN REGRESSION AND CLASSIFICATION MODELS
# --------------------------------------------------

def train_window_models(window, data):

    window_name = window["name"]

    print("\n" + "=" * 75)
    print("TRAINING MODELS:", window_name.upper())
    print("=" * 75)

    X_train = data["X_train"]
    X_val = data["X_val"]

    y_reg_train = data["y_reg_train"]
    y_reg_val = data["y_reg_val"]

    y_cls_train = data["y_cls_train"]
    y_cls_val = data["y_cls_val"]

    # --------------------------------------------------
    # 8.1 TRAIN REGRESSOR
    # --------------------------------------------------

    print("\nTRAINING XGBOOST REGRESSOR")
    print("-" * 60)

    regressor = xgb.XGBRegressor(
        **REGRESSOR_PARAMS
    )

    regressor.fit(
        X_train,
        y_reg_train,
        eval_set=[(X_val, y_reg_val)],
        verbose=50
    )

    print("Regressor best iteration:", regressor.best_iteration)
    print("Regressor best MAE:", regressor.best_score)

    # --------------------------------------------------
    # 8.2 TRAIN ZERO-SALES CLASSIFIER
    # --------------------------------------------------

    print("\nTRAINING ZERO-SALES CLASSIFIER")
    print("-" * 60)

    classifier_params = CLASSIFIER_BASE_PARAMS.copy()

    classifier_params["scale_pos_weight"] = (
        data["scale_pos_weight"]
    )

    classifier = xgb.XGBClassifier(
        **classifier_params
    )

    classifier.fit(
        X_train,
        y_cls_train,
        eval_set=[(X_val, y_cls_val)],
        verbose=50
    )

    print("Classifier best iteration:", classifier.best_iteration)
    print("Classifier best PR-AUC:", classifier.best_score)

    # --------------------------------------------------
    # 8.3 SAVE WINDOW MODELS
    # --------------------------------------------------

    window_dir = OUTPUT_DIR / window_name.lower()
    window_dir.mkdir(parents=True, exist_ok=True)

    regressor_path = (
        window_dir / "regressor.json"
    )

    classifier_path = (
        window_dir / "classifier.json"
    )

    regressor.save_model(str(regressor_path))
    classifier.save_model(str(classifier_path))

    # --------------------------------------------------
    # 8.4 SAVE FEATURE IMPORTANCE
    # --------------------------------------------------

    regression_importance = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": regressor.feature_importances_
    }).sort_values(
        "importance",
        ascending=False
    )

    classifier_importance = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": classifier.feature_importances_
    }).sort_values(
        "importance",
        ascending=False
    )

    regression_importance.to_csv(
        window_dir / "regression_feature_importance.csv",
        index=False
    )

    classifier_importance.to_csv(
        window_dir / "classifier_feature_importance.csv",
        index=False
    )

    print("\nMODELS SAVED")
    print("Regressor:", regressor_path)
    print("Classifier:", classifier_path)

    return regressor, classifier

# --------------------------------------------------
# 9. RECURSIVE FORECASTING
# --------------------------------------------------

def recursive_forecast(
    df,
    window,
    regressor,
    classifier,
    category_values
):

    window_name = window["name"]

    cutoff_date = pd.Timestamp(window["cutoff"])
    forecast_start = pd.Timestamp(window["forecast_start"])
    forecast_end = pd.Timestamp(window["forecast_end"])

    print("\nRECURSIVE FORECAST:", window_name.upper())
    print("-" * 60)

    # --------------------------------------------------
    # 9.1 PREPARE HISTORICAL SALES
    # --------------------------------------------------

    history_start = cutoff_date - pd.Timedelta(days=27)

    history_df = df[
        (df["date"] >= history_start)
        & (df["date"] <= cutoff_date)
    ].copy()

    history_df = history_df.sort_values(
        ["store_nbr", "family", "date"]
    )

    histories = {}

    for (store, family), group in history_df.groupby(
        ["store_nbr", "family"],
        observed=True
    ):

        values = group[TARGET].astype(float).tolist()

        assert len(values) == 28

        histories[(store, family)] = values

    assert len(histories) == 1782

    print("Historical series:", len(histories))
    print("History dates:", history_start.date(), "to", cutoff_date.date())

    # --------------------------------------------------
    # 9.2 PREPARE FUTURE CALENDAR DATA
    # --------------------------------------------------

    future_df = df[
        (df["date"] >= forecast_start)
        & (df["date"] <= forecast_end)
    ].copy()

    future_df = future_df.sort_values(
        ["date", "store_nbr", "family"]
    ).reset_index(drop=True)

    assert len(future_df) == 26_730

    # Keep actual sales separate.
    actuals = future_df[
        ["date", "store_nbr", "family", TARGET]
    ].copy()

    # Actual target must not enter recursive forecasting.
    future_features = future_df.drop(
        columns=[TARGET]
    ).copy()

    # Use only oil information available at the cutoff.
    known_oil = df.loc[
        (df["date"] <= cutoff_date)
        & df["oil_price"].notna(),
        "oil_price"
    ]

    assert not known_oil.empty

    last_known_oil_price = float(known_oil.iloc[-1])

    future_features["oil_price"] = last_known_oil_price
    future_features["oil_price_missing"] = 0

    print("Last known oil price:", last_known_oil_price)

    # --------------------------------------------------
    # 9.3 FORECAST EACH STRATEGY INDEPENDENTLY
    # --------------------------------------------------

    strategies = ["baseline"] + [
        f"threshold_{threshold:.2f}"
        for threshold in THRESHOLDS
    ]

    all_predictions = []

    for strategy in strategies:

        print("\nStrategy:", strategy)

        # Each strategy starts from identical actual history.
        strategy_histories = {
            key: values.copy()
            for key, values in histories.items()
        }

        strategy_predictions = []

        for forecast_date in pd.date_range(
            forecast_start,
            forecast_end,
            freq="D"
        ):

            daily_df = future_features[
                future_features["date"] == forecast_date
            ].copy()

            daily_records = []
            daily_keys = []

            # Build features using only past actuals/predictions.
            for _, row in daily_df.iterrows():

                key = (
                    row["store_nbr"],
                    row["family"]
                )

                previous_sales = strategy_histories[key]

                assert len(previous_sales) >= 28

                record = {
                    col: row[col]
                    for col in FEATURE_COLUMNS
                }

                record["lag_7"] = previous_sales[-7]
                record["lag_14"] = previous_sales[-14]
                record["lag_28"] = previous_sales[-28]

                record["rolling_mean_7"] = float(
                    np.mean(previous_sales[-7:])
                )

                record["rolling_mean_28"] = float(
                    np.mean(previous_sales[-28:])
                )

                record["rolling_std_7"] = float(
                    np.std(previous_sales[-7:], ddof=1)
                )

                daily_records.append(record)
                daily_keys.append(key)

            X_day = pd.DataFrame(
                daily_records,
                columns=FEATURE_COLUMNS
            )

            # Restore exactly the training category levels.
            for col in CATEGORICAL_FEATURES:

                X_day[col] = pd.Categorical(
                    X_day[col].astype(str),
                    categories=category_values[col]
                )

                assert X_day[col].notna().all(), (
                    f"Unknown category in {col}"
                )

            assert not X_day.isna().any().any(), (
                f"Missing recursive features on {forecast_date.date()}"
            )

            # Regression predictions.
            raw_predictions = np.maximum(
                regressor.predict(X_day),
                0
            )

            # Classifier zero-sales probabilities.
            probabilities = classifier.predict_proba(
                X_day
            )[:, 1]

            if strategy == "baseline":

                final_predictions = raw_predictions.copy()

            else:

                threshold = float(
                    strategy.split("_")[1]
                )

                final_predictions = np.where(
                    probabilities >= threshold,
                    0.0,
                    raw_predictions
                )

            # Update recursive history only after the entire
            # day's predictions have been generated.
            for i, key in enumerate(daily_keys):

                predicted_sales = float(
                    final_predictions[i]
                )

                strategy_histories[key].append(
                    predicted_sales
                )

                strategy_predictions.append({
                    "date": forecast_date,
                    "store_nbr": key[0],
                    "family": key[1],
                    "strategy": strategy,
                    "raw_regression_prediction": float(
                        raw_predictions[i]
                    ),
                    "probability_zero": float(
                        probabilities[i]
                    ),
                    "predicted_sales": predicted_sales
                })

            print(
                forecast_date.date(),
                "| records:",
                len(daily_records),
                "| predicted total:",
                f"{final_predictions.sum():,.2f}"
            )

        all_predictions.extend(strategy_predictions)

    forecast_results = pd.DataFrame(all_predictions)

    # --------------------------------------------------
    # 9.4 JOIN ACTUALS AFTER ALL PREDICTIONS
    # --------------------------------------------------

    forecast_results = forecast_results.merge(
        actuals,
        on=["date", "store_nbr", "family"],
        how="left",
        validate="many_to_one"
    )

    assert forecast_results[TARGET].notna().all()

    expected_rows = 26_730 * len(strategies)

    assert len(forecast_results) == expected_rows

    print("\nRecursive forecast rows:", f"{len(forecast_results):,}")

    return forecast_results

# --------------------------------------------------
# 10. EVALUATE FORECAST STRATEGIES
# --------------------------------------------------

def evaluate_forecasts(forecast_df, window_name):

    print("\nEVALUATION:", window_name.upper())
    print("-" * 75)

    results = []

    for strategy, group in forecast_df.groupby("strategy"):

        actual = group[TARGET].to_numpy(dtype=float)

        predicted = group[
            "predicted_sales"
        ].to_numpy(dtype=float)

        probabilities = group[
            "probability_zero"
        ].to_numpy(dtype=float)

        # Sales forecasting metrics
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

        # Zero-sales classification diagnostics.
        actual_zero = (actual == 0).astype("int8")

        classification_threshold = (
            0.50
            if strategy == "baseline"
            else float(strategy.split("_")[1])
        )

        predicted_zero = (
            probabilities >= classification_threshold
        ).astype("int8")

        tn, fp, fn, tp = confusion_matrix(
            actual_zero,
            predicted_zero,
            labels=[0, 1]
        ).ravel()

        precision = precision_score(
            actual_zero,
            predicted_zero,
            zero_division=0
        )

        recall = recall_score(
            actual_zero,
            predicted_zero,
            zero_division=0
        )

        f1 = f1_score(
            actual_zero,
            predicted_zero,
            zero_division=0
        )

        metrics = {
            "window": window_name,
            "strategy": strategy,
            "MAE": float(mae),
            "RMSE": float(rmse),
            "RMSLE": float(rmsle),
            "WAPE_pct": float(wape),
            "bias": float(bias),
            "total_predicted": float(predicted.sum()),
            "total_actual": float(actual.sum()),
            "zero_predictions": int(
                (predicted == 0).sum()
            ),
            "actual_zero_records": int(actual_zero.sum()),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "zero_precision": float(precision),
            "zero_recall": float(recall),
            "zero_F1": float(f1),
            "classification_threshold": classification_threshold
        }

        results.append(metrics)

    metrics_df = pd.DataFrame(results)

    print(
        metrics_df[
            [
                "strategy",
                "MAE",
                "RMSE",
                "RMSLE",
                "WAPE_pct",
                "bias",
                "zero_precision",
                "zero_recall",
                "zero_F1"
            ]
        ].round(4).to_string(index=False)
    )

    return metrics_df

# --------------------------------------------------
# 11. EXECUTE MULTI-WINDOW BACKTESTING
# --------------------------------------------------

def main():

    start_time = time.time()

    print("\nSTARTING MULTI-WINDOW BACKTESTING")

    df = load_data()

    all_forecasts = []
    all_metrics = []

    for window in WINDOWS:

        print("\n" + "=" * 80)
        print("BACKTEST WINDOW:", window["name"].upper())
        print("=" * 80)

        # Prepare training and early-stopping data.
        train_df, validation_df = prepare_window_training(
            df,
            window
        )

        data = build_training_features(
            train_df,
            validation_df
        )

        # Train independent models.
        regressor, classifier = train_window_models(
            window,
            data
        )

        # Recursive forecast.
        forecast_df = recursive_forecast(
            df,
            window,
            regressor,
            classifier,
            data["category_values"]
        )

        # Evaluate strategies.
        metrics_df = evaluate_forecasts(
            forecast_df,
            window["name"]
        )

        # Save individual window outputs.
        window_dir = (
            OUTPUT_DIR / window["name"].lower()
        )

        forecast_path = (
            window_dir / "recursive_forecasts.parquet"
        )

        metrics_path = (
            window_dir / "forecast_metrics.csv"
        )

        forecast_df.to_parquet(
            forecast_path,
            index=False,
            compression="snappy"
        )

        metrics_df.to_csv(
            metrics_path,
            index=False
        )

        all_forecasts.append(forecast_df)
        all_metrics.append(metrics_df)

        print("\nWINDOW COMPLETED:", window["name"])

    # --------------------------------------------------
    # 11.1 COMBINE ALL WINDOWS
    # --------------------------------------------------

    combined_forecasts = pd.concat(
        all_forecasts,
        ignore_index=True
    )

    combined_metrics = pd.concat(
        all_metrics,
        ignore_index=True
    )

    combined_forecast_path = (
        OUTPUT_DIR / "all_window_forecasts.parquet"
    )

    combined_metrics_path = (
        OUTPUT_DIR / "all_window_metrics.csv"
    )

    combined_forecasts.to_parquet(
        combined_forecast_path,
        index=False,
        compression="snappy"
    )

    combined_metrics.to_csv(
        combined_metrics_path,
        index=False
    )

    # --------------------------------------------------
    # 11.2 POOLED METRICS ACROSS ALL WINDOWS
    # --------------------------------------------------

    pooled_metrics = evaluate_forecasts(
        combined_forecasts,
        "ALL_WINDOWS_POOLED"
    )

    pooled_metrics_path = (
        OUTPUT_DIR / "pooled_metrics.csv"
    )

    pooled_metrics.to_csv(
        pooled_metrics_path,
        index=False
    )

    # --------------------------------------------------
    # 11.3 FINAL SUMMARY
    # --------------------------------------------------

    elapsed = time.time() - start_time

    print("\n" + "=" * 80)
    print("MULTI-WINDOW BACKTESTING COMPLETED")
    print("=" * 80)

    print("Windows completed:", len(WINDOWS))

    print(
        "Forecast records:",
        f"{len(combined_forecasts):,}"
    )

    print(
        "Total execution time (minutes):",
        round(elapsed / 60, 2)
    )

    print("\nWINDOW-BY-WINDOW WAPE")

    print(
        combined_metrics.pivot(
            index="window",
            columns="strategy",
            values="WAPE_pct"
        ).round(4).to_string()
    )

    print("\nPOOLED METRICS")

    print(
        pooled_metrics[
            [
                "strategy",
                "MAE",
                "RMSE",
                "RMSLE",
                "WAPE_pct",
                "bias",
                "zero_F1"
            ]
        ].round(4).to_string(index=False)
    )

    print("\nSAVED OUTPUTS")
    print("Forecasts:", combined_forecast_path)
    print("Window metrics:", combined_metrics_path)
    print("Pooled metrics:", pooled_metrics_path)

    print("\nDEMANDIQ MULTI-WINDOW BACKTEST FINISHED")


if __name__ == "__main__":
    main()