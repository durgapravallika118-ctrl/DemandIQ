import time
from pathlib import Path

import xgboost as xgb
import pandas as pd

import multi_window_backtest as bt


print("\n" + "=" * 80)
print("DEMANDIQ - JUNE REGRESSOR ESTIMATOR EXPERIMENT")
print("=" * 80)

start_time = time.time()

# --------------------------------------------------
# 1. EXPERIMENT CONFIGURATION
# --------------------------------------------------

EXPERIMENT_DIR = Path(
    "models/xgboost/multi_window_backtest/"
    "june_estimator_experiment"
)

EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)

JUNE_WINDOW = next(
    window for window in bt.WINDOWS
    if window["name"] == "June"
)

ORIGINAL_DIR = (
    bt.OUTPUT_DIR / "june"
)

ORIGINAL_REGRESSOR_PATH = (
    ORIGINAL_DIR / "regressor.json"
)

ORIGINAL_CLASSIFIER_PATH = (
    ORIGINAL_DIR / "classifier.json"
)

ORIGINAL_FORECAST_PATH = (
    ORIGINAL_DIR / "recursive_forecasts.parquet"
)

# --------------------------------------------------
# 2. LOAD ORIGINAL JUNE DATA SPLIT
# --------------------------------------------------

df = bt.load_data()

train_df, validation_df = (
    bt.prepare_window_training(
        df,
        JUNE_WINDOW
    )
)

data = bt.build_training_features(
    train_df,
    validation_df
)

# --------------------------------------------------
# 3. LOAD ORIGINAL MODELS
# --------------------------------------------------

print("\nLOADING ORIGINAL JUNE MODELS")

original_regressor = xgb.XGBRegressor()
original_regressor.load_model(
    str(ORIGINAL_REGRESSOR_PATH)
)

classifier = xgb.XGBClassifier()
classifier.load_model(
    str(ORIGINAL_CLASSIFIER_PATH)
)

print(
    "Original regressor best iteration:",
    getattr(original_regressor, "best_iteration", "Unavailable")
)

print(
    "Original regressor best score:",
    getattr(original_regressor, "best_score", "Unavailable")
)

# --------------------------------------------------
# 4. TRAIN EXPERIMENTAL REGRESSOR
# --------------------------------------------------

print("\nTRAINING EXPERIMENTAL REGRESSOR")
print("-" * 70)

experimental_params = (
    bt.REGRESSOR_PARAMS.copy()
)

experimental_params["n_estimators"] = 1000

experimental_regressor = xgb.XGBRegressor(
    **experimental_params
)

experimental_regressor.fit(
    data["X_train"],
    data["y_reg_train"],
    eval_set=[
        (
            data["X_val"],
            data["y_reg_val"]
        )
    ],
    verbose=50
)

print(
    "\nExperimental best iteration:",
    experimental_regressor.best_iteration
)

print(
    "Experimental best validation MAE:",
    experimental_regressor.best_score
)

EXPERIMENTAL_MODEL_PATH = (
    EXPERIMENT_DIR / "regressor_1000.json"
)

experimental_regressor.save_model(
    str(EXPERIMENTAL_MODEL_PATH)
)

# --------------------------------------------------
# 5. RUN RECURSIVE FORECAST
# --------------------------------------------------

print("\nRUNNING EXPERIMENTAL JUNE RECURSIVE FORECAST")

experimental_forecasts = (
    bt.recursive_forecast(
        df,
        JUNE_WINDOW,
        experimental_regressor,
        classifier,
        data["category_values"]
    )
)

EXPERIMENTAL_FORECAST_PATH = (
    EXPERIMENT_DIR / "recursive_forecasts_1000.parquet"
)

experimental_forecasts.to_parquet(
    EXPERIMENTAL_FORECAST_PATH,
    index=False
)

# --------------------------------------------------
# 6. EVALUATE ORIGINAL AND EXPERIMENTAL FORECASTS
# --------------------------------------------------

print("\nLOADING ORIGINAL JUNE FORECAST")

original_forecasts = pd.read_parquet(
    ORIGINAL_FORECAST_PATH
)

original_metrics = bt.evaluate_forecasts(
    original_forecasts,
    "June Original 500"
)

experimental_metrics = bt.evaluate_forecasts(
    experimental_forecasts,
    "June Experimental 1000"
)

# --------------------------------------------------
# 7. COMPARE RESULTS
# --------------------------------------------------

comparison_columns = [
    "strategy",
    "MAE",
    "RMSE",
    "RMSLE",
    "WAPE_pct",
    "bias",
    "zero_F1"
]

comparison = original_metrics[
    comparison_columns
].merge(
    experimental_metrics[
        comparison_columns
    ],
    on="strategy",
    suffixes=("_500", "_1000")
)

comparison["WAPE_change"] = (
    comparison["WAPE_pct_1000"]
    - comparison["WAPE_pct_500"]
)

comparison["MAE_change"] = (
    comparison["MAE_1000"]
    - comparison["MAE_500"]
)

comparison_path = (
    EXPERIMENT_DIR / "comparison_500_vs_1000.csv"
)

comparison.to_csv(
    comparison_path,
    index=False
)

print("\n" + "=" * 80)
print("JUNE ESTIMATOR COMPARISON")
print("=" * 80)

print(
    comparison.round(5).to_string(index=False)
)

# --------------------------------------------------
# 8. SAVE EXPERIMENT SUMMARY
# --------------------------------------------------

summary = {
    "window": "June",
    "original_n_estimators": 500,
    "experimental_n_estimators": 1000,
    "original_best_iteration": getattr(
        original_regressor,
        "best_iteration",
        None
    ),
    "original_best_score": getattr(
        original_regressor,
        "best_score",
        None
    ),
    "experimental_best_iteration": int(
        experimental_regressor.best_iteration
    ),
    "experimental_best_score": float(
        experimental_regressor.best_score
    ),
    "training_rows": len(data["X_train"]),
    "validation_rows": len(data["X_val"]),
    "forecast_rows": len(experimental_forecasts),
    "elapsed_minutes": round(
        (time.time() - start_time) / 60,
        2
    )
}

import json

with open(
    EXPERIMENT_DIR / "experiment_summary.json",
    "w"
) as file:
    json.dump(
        summary,
        file,
        indent=4
    )

print("\nEXPERIMENT COMPLETED")
print("Experimental model:", EXPERIMENTAL_MODEL_PATH)
print("Forecasts:", EXPERIMENTAL_FORECAST_PATH)
print("Comparison:", comparison_path)
print("Elapsed minutes:", summary["elapsed_minutes"])
