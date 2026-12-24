
import json
import time
import numpy as np
import pandas as pd
import xgboost as xgb
import mlflow
import mlflow.xgboost

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("=" * 75)
print("DEMANDIQ - XGBOOST MODEL TRAINING")
print("=" * 75)

start_time = time.time()

# --------------------------------------------------
# 1. LOAD PREPROCESSED DATA
# --------------------------------------------------

print("\n1. LOADING DATASETS")
print("-" * 50)

data_dir = Path("data/processed/xgboost")

train = pd.read_parquet(data_dir / "train_model.parquet")
validation = pd.read_parquet(
    data_dir / "validation_model.parquet"
)

target = "total_sales"

categorical_features = [
    "store_nbr",
    "family",
    "city",
    "state",
    "store_type"
]

feature_columns = [
    col for col in train.columns
    if col != target
]

X_train = train[feature_columns].copy()
y_train = train[target]

X_val = validation[feature_columns].copy()
y_val = validation[target]

# Restore categorical data types after Parquet loading
for col in categorical_features:

    categories = sorted(
        train[col].astype(str).unique().tolist()
    )

    X_train[col] = pd.Categorical(
        train[col].astype(str),
        categories=categories
    )

    X_val[col] = pd.Categorical(
        validation[col].astype(str),
        categories=categories
    )

print("Training records:", f"{len(X_train):,}")
print("Validation records:", f"{len(X_val):,}")
print("Features:", len(feature_columns))

# --------------------------------------------------
# 2. VERIFY CATEGORICAL FEATURES
# --------------------------------------------------

print("\n2. CATEGORICAL FEATURE VALIDATION")
print("-" * 50)

for col in categorical_features:
    assert isinstance(
        X_train[col].dtype,
        pd.CategoricalDtype
    )
    assert isinstance(
        X_val[col].dtype,
        pd.CategoricalDtype
    )
    assert X_train[col].cat.categories.equals(
        X_val[col].cat.categories
    )

    print(
        f"{col}: "
        f"{len(X_train[col].cat.categories)} categories"
    )

# --------------------------------------------------
# 3. DEFINE XGBOOST MODEL
# --------------------------------------------------

print("\n3. MODEL CONFIGURATION")
print("-" * 50)

params = {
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

for key, value in params.items():
    print(f"{key}: {value}")

model = xgb.XGBRegressor(**params)

# --------------------------------------------------
# 4. TRAIN MODEL WITH EARLY STOPPING
# --------------------------------------------------

print("\n4. STARTING MODEL TRAINING")
print("-" * 50)

model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    verbose=25
)

print("\nMODEL TRAINING COMPLETED")

print(
    "Best iteration:",
    model.best_iteration
)

print(
    "Best validation MAE:",
    model.best_score
)

# --------------------------------------------------
# 5. GENERATE VALIDATION PREDICTIONS
# --------------------------------------------------

print("\n5. GENERATING VALIDATION PREDICTIONS")
print("-" * 50)

predictions = model.predict(X_val)

# Sales cannot be negative.
predictions = np.maximum(predictions, 0)

# --------------------------------------------------
# 6. EVALUATE MODEL
# --------------------------------------------------

print("\n6. MODEL EVALUATION")
print("-" * 50)

actual = y_val.to_numpy()

mae = mean_absolute_error(actual, predictions)

rmse = np.sqrt(
    mean_squared_error(actual, predictions)
)

rmsle = np.sqrt(
    np.mean(
        (
            np.log1p(actual)
            - np.log1p(predictions)
        ) ** 2
    )
)

wape = (
    np.abs(actual - predictions).sum()
    / np.abs(actual).sum()
) * 100

r2 = r2_score(actual, predictions)

metrics = {
    "MAE": float(mae),
    "RMSE": float(rmse),
    "RMSLE": float(rmsle),
    "WAPE": float(wape),
    "R2": float(r2)
}

for name, value in metrics.items():
    print(f"{name}: {value:.6f}")

# --------------------------------------------------
# 7. PREDICTION DIAGNOSTICS
# --------------------------------------------------

print("\n7. PREDICTION DIAGNOSTICS")
print("-" * 50)

print("Actual average:", round(actual.mean(), 2))
print("Predicted average:", round(predictions.mean(), 2))

print("Actual minimum:", round(actual.min(), 2))
print("Predicted minimum:", round(predictions.min(), 2))

print("Actual maximum:", round(actual.max(), 2))
print("Predicted maximum:", round(predictions.max(), 2))

print(
    "Prediction bias:",
    round(np.mean(predictions - actual), 2)
)

print(
    "Actual zero-sales records:",
    int((actual == 0).sum())
)

print(
    "Predicted zero-sales records:",
    int((predictions == 0).sum())
)

# --------------------------------------------------
# 8. SAVE MODEL AND RESULTS
# --------------------------------------------------

print("\n8. SAVING MODEL")
print("-" * 50)

output_dir = Path("models/xgboost")
output_dir.mkdir(parents=True, exist_ok=True)

model_path = output_dir / "demandiq_xgboost.json"

model.save_model(str(model_path))

# Save feature importance
importance = pd.DataFrame({
    "feature": feature_columns,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

importance_path = output_dir / "feature_importance.csv"
importance.to_csv(importance_path, index=False)

# Save metrics
metrics_path = output_dir / "metrics.json"

with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=4)

# Save validation predictions
prediction_df = validation[
    ["store_nbr", "family", "days_since_start", target]
].copy()

# Reconstruct original date
prediction_df["date"] = (
    pd.Timestamp("2013-01-01")
    + pd.to_timedelta(
        prediction_df["days_since_start"],
        unit="D"
    )
)

prediction_df = prediction_df[
    ["date", "store_nbr", "family", target]
].copy()

prediction_df["predicted_sales"] = predictions

prediction_path = (
    output_dir / "validation_predictions.parquet"
)

prediction_df.to_parquet(
    prediction_path,
    index=False,
    compression="snappy"
)

print("Model:", model_path)
print("Feature importance:", importance_path)
print("Metrics:", metrics_path)
print("Predictions:", prediction_path)

# --------------------------------------------------
# 9. MLFLOW EXPERIMENT TRACKING
# --------------------------------------------------

print("\n9. MLFLOW EXPERIMENT TRACKING")
print("-" * 50)

mlflow.set_tracking_uri("file:./mlruns")

mlflow.set_experiment("DemandIQ-XGBoost")

with mlflow.start_run(run_name="XGBoost-Baseline"):

    mlflow.log_params(params)

    mlflow.log_param(
        "training_rows",
        len(X_train)
    )

    mlflow.log_param(
        "validation_rows",
        len(X_val)
    )

    mlflow.log_param(
        "feature_count",
        len(feature_columns)
    )

    mlflow.log_param(
        "best_iteration",
        model.best_iteration
    )

    mlflow.log_metrics(metrics)

    mlflow.log_artifact(str(model_path))
    mlflow.log_artifact(str(importance_path))
    mlflow.log_artifact(str(metrics_path))

print("MLflow experiment logged successfully")

# --------------------------------------------------
# 10. TRAINING SUMMARY
# --------------------------------------------------

elapsed = time.time() - start_time

print("\n10. TRAINING SUMMARY")
print("-" * 50)

print("Algorithm: XGBoost Regressor")
print("Training records:", f"{len(X_train):,}")
print("Validation records:", f"{len(X_val):,}")
print("Best iteration:", model.best_iteration)
print("Training time (minutes):", round(elapsed / 60, 2))

print("\nTOP 15 IMPORTANT FEATURES")
print(importance.head(15).to_string(index=False))

print("\nXGBOOST MODEL TRAINING COMPLETED")
print("=" * 75)
