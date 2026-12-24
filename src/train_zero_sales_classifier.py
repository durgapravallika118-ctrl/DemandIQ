import json
import time
import numpy as np
import pandas as pd
import xgboost as xgb

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    balanced_accuracy_score
)

print("=" * 75)
print("DEMANDIQ - ZERO SALES CLASSIFICATION")
print("=" * 75)

start_time = time.time()

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

print("\n1. LOADING DATASETS")
print("-" * 50)

data_dir = Path("data/processed/xgboost")

train = pd.read_parquet(data_dir / "train_model.parquet")
validation = pd.read_parquet(data_dir / "validation_model.parquet")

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
X_val = validation[feature_columns].copy()

# 1 = zero sales, 0 = positive sales
y_train = (train[target] == 0).astype("int8")
y_val = (validation[target] == 0).astype("int8")

# Restore categorical data types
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

print("Training zero-sales rate:", round(y_train.mean() * 100, 2), "%")
print("Validation zero-sales rate:", round(y_val.mean() * 100, 2), "%")

# --------------------------------------------------
# 2. CLASS WEIGHT
# --------------------------------------------------

print("\n2. CLASS BALANCE")
print("-" * 50)

zero_count = int(y_train.sum())
positive_count = int((y_train == 0).sum())

scale_pos_weight = positive_count / zero_count

print("Zero-sales records:", f"{zero_count:,}")
print("Positive-sales records:", f"{positive_count:,}")
print("Scale positive weight:", round(scale_pos_weight, 4))

# --------------------------------------------------
# 3. MODEL CONFIGURATION
# --------------------------------------------------

print("\n3. MODEL CONFIGURATION")
print("-" * 50)

params = {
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
    "scale_pos_weight": scale_pos_weight,
    "random_state": 42,
    "n_jobs": 2,
    "early_stopping_rounds": 30
}

for key, value in params.items():
    print(f"{key}: {value}")

model = xgb.XGBClassifier(**params)

# --------------------------------------------------
# 4. TRAIN
# --------------------------------------------------

print("\n4. TRAINING CLASSIFIER")
print("-" * 50)

model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    verbose=25
)

print("\nCLASSIFIER TRAINING COMPLETED")
print("Best iteration:", model.best_iteration)
print("Best validation PR-AUC:", model.best_score)

# --------------------------------------------------
# 5. PREDICTIONS
# --------------------------------------------------

print("\n5. GENERATING VALIDATION PREDICTIONS")
print("-" * 50)

probabilities = model.predict_proba(X_val)[:, 1]

threshold = 0.5
predicted_zero = (probabilities >= threshold).astype("int8")

actual_zero = y_val.to_numpy()

# --------------------------------------------------
# 6. EVALUATION
# --------------------------------------------------

print("\n6. CLASSIFICATION METRICS")
print("-" * 50)

metrics = {
    "accuracy": float(accuracy_score(actual_zero, predicted_zero)),
    "balanced_accuracy": float(
        balanced_accuracy_score(actual_zero, predicted_zero)
    ),
    "precision": float(
        precision_score(actual_zero, predicted_zero, zero_division=0)
    ),
    "recall": float(
        recall_score(actual_zero, predicted_zero, zero_division=0)
    ),
    "f1": float(
        f1_score(actual_zero, predicted_zero, zero_division=0)
    ),
    "roc_auc": float(
        roc_auc_score(actual_zero, probabilities)
    ),
    "pr_auc": float(
        average_precision_score(actual_zero, probabilities)
    )
}

for name, value in metrics.items():
    print(f"{name}: {value:.6f}")

tn, fp, fn, tp = confusion_matrix(
    actual_zero,
    predicted_zero,
    labels=[0, 1]
).ravel()

print("\nCONFUSION MATRIX")
print("True positive-sales predicted positive:", tn)
print("Positive-sales incorrectly predicted zero:", fp)
print("Zero-sales incorrectly predicted positive:", fn)
print("Zero-sales correctly detected:", tp)

print("\nZERO-SALES DETECTION")
print("Actual zero-sales:", int(actual_zero.sum()))
print("Predicted zero-sales:", int(predicted_zero.sum()))

# --------------------------------------------------
# 7. SAVE MODEL AND RESULTS
# --------------------------------------------------

print("\n7. SAVING MODEL AND RESULTS")
print("-" * 50)

output_dir = Path("models/xgboost")
output_dir.mkdir(parents=True, exist_ok=True)

model_path = output_dir / "demandiq_zero_sales_classifier.json"
model.save_model(str(model_path))

importance = pd.DataFrame({
    "feature": feature_columns,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

importance_path = output_dir / "zero_sales_feature_importance.csv"
importance.to_csv(importance_path, index=False)

metrics["classification_threshold"] = threshold
metrics["best_iteration"] = int(model.best_iteration)
metrics["training_zero_sales_rate"] = float(y_train.mean())
metrics["validation_zero_sales_rate"] = float(y_val.mean())

metrics_path = output_dir / "zero_sales_classifier_metrics.json"

with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=4)

prediction_df = validation[
    ["store_nbr", "family", "days_since_start", target]
].copy()

prediction_df["date"] = (
    pd.Timestamp("2013-01-01")
    + pd.to_timedelta(
        prediction_df["days_since_start"],
        unit="D"
    )
)

prediction_df["actual_zero"] = actual_zero
prediction_df["probability_zero"] = probabilities
prediction_df["predicted_zero"] = predicted_zero

prediction_df = prediction_df[
    [
        "date",
        "store_nbr",
        "family",
        target,
        "actual_zero",
        "probability_zero",
        "predicted_zero"
    ]
]

prediction_path = output_dir / "zero_sales_classifier_predictions.parquet"

prediction_df.to_parquet(
    prediction_path,
    index=False,
    compression="snappy"
)

print("Model:", model_path)
print("Metrics:", metrics_path)
print("Feature importance:", importance_path)
print("Predictions:", prediction_path)

# --------------------------------------------------
# 8. FEATURE IMPORTANCE
# --------------------------------------------------

print("\n8. TOP 15 IMPORTANT FEATURES")
print("-" * 50)
print(importance.head(15).to_string(index=False))

# --------------------------------------------------
# 9. SUMMARY
# --------------------------------------------------

elapsed = time.time() - start_time

print("\n9. TRAINING SUMMARY")
print("-" * 50)

print("Algorithm: XGBoost Classifier")
print("Target: Zero sales detection")
print("Training records:", f"{len(X_train):,}")
print("Validation records:", f"{len(X_val):,}")
print("Best iteration:", model.best_iteration)
print("Training time (minutes):", round(elapsed / 60, 2))

print("\nZERO-SALES CLASSIFIER COMPLETED")
print("=" * 75)
