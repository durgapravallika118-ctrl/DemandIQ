import json
import mlflow
import mlflow.xgboost
import xgboost as xgb

from pathlib import Path

print("=" * 75)
print("DEMANDIQ - MLFLOW MODEL LOGGING")
print("=" * 75)

# File paths
model_path = Path("models/xgboost/demandiq_xgboost.json")
metrics_path = Path("models/xgboost/metrics.json")
importance_path = Path("models/xgboost/feature_importance.csv")

# Load metrics
with open(metrics_path, "r") as f:
    metrics = json.load(f)

# Load saved model
model = xgb.XGBRegressor()
model.load_model(model_path)

# MLflow configuration
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("DemandIQ-XGBoost")

print("\n1. Starting MLflow run")

with mlflow.start_run(run_name="XGBoost-Baseline-Recovered"):

    # Log parameters
    params = {
        "objective": "reg:squarederror",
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
        "best_iteration": 97
    }

    mlflow.log_params(params)

    # Log metrics
    for name, value in metrics.items():
        if isinstance(value, (int, float)):
            mlflow.log_metric(name, float(value))

    # Log model
    mlflow.xgboost.log_model(
        xgb_model=model,
        name="xgboost_model"
    )

    # Log feature importance
    mlflow.log_artifact(str(importance_path))

    # Log evaluation metrics file
    mlflow.log_artifact(str(metrics_path))

    print("\n2. Model and artifacts logged")

    print("Run ID:", mlflow.active_run().info.run_id)

print("\n3. MLFLOW TRACKING COMPLETED")
print("Tracking directory: ./mlruns")