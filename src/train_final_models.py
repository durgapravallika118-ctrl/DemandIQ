import json
import numpy as np
import pandas as pd
import xgboost as xgb

from pathlib import Path

print("=" * 80)
print("DEMANDIQ - FINAL MODEL TRAINING")
print("=" * 80)

DATA_PATH = Path("data/processed/model_dataset.parquet")
MODEL_DIR = Path("models/xgboost")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

REGRESSOR_PATH = MODEL_DIR / "demandiq_final_regressor.json"
CLASSIFIER_PATH = MODEL_DIR / "demandiq_final_zero_classifier.json"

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
# 1. LOAD FULL LABELED DATASET
# --------------------------------------------------

df = pd.read_parquet(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

origin = pd.Timestamp("2013-01-01")
df["days_since_start"] = (df["date"] - origin).dt.days

df = df.sort_values(
    ["date", "store_nbr", "family"]
).reset_index(drop=True)

print("\n1. FULL DATASET")
print("Shape:", df.shape)
print("Date range:", df["date"].min().date(), "to", df["date"].max().date())
print("Rows:", len(df))

# --------------------------------------------------
# 2. PREPARE MODEL INPUT
# --------------------------------------------------

X = df[FEATURE_COLUMNS].copy()
y_reg = df["total_sales"].astype("float64")

for column in CATEGORICAL_COLUMNS:
    X[column] = pd.Categorical(
        X[column],
        categories=sorted(X[column].dropna().unique())
    )

assert len(X) == 3000888
assert X.columns.tolist() == FEATURE_COLUMNS
assert not y_reg.isna().any()
assert (y_reg >= 0).all()

print("\n2. MODEL INPUT")
print("Features:", len(FEATURE_COLUMNS))
print("Categorical columns:", CATEGORICAL_COLUMNS)
print("Missing target values:", y_reg.isna().sum())

# --------------------------------------------------
# 3. TRAIN FINAL SALES REGRESSOR
# --------------------------------------------------

print("\n3. TRAINING FINAL XGBOOST REGRESSOR")

regressor = xgb.XGBRegressor(
    objective="reg:squarederror",
    eval_metric="mae",
    tree_method="hist",
    enable_categorical=True,
    n_estimators=150,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=2
)

regressor.fit(X, y_reg, verbose=False)

regressor.save_model(REGRESSOR_PATH)

print("Regressor saved:", REGRESSOR_PATH)
print("Estimators:", regressor.n_estimators)

# --------------------------------------------------
# 4. PREPARE ZERO-SALES CLASSIFIER
# --------------------------------------------------

print("\n4. PREPARING ZERO-SALES CLASSIFIER")

y_zero = (y_reg == 0).astype("int8")

zero_count = int(y_zero.sum())
positive_count = int((y_zero == 0).sum())

scale_pos_weight = positive_count / zero_count

print("Zero-sales records:", zero_count)
print("Positive-sales records:", positive_count)
print("Zero-sales percentage:", round(zero_count / len(y_zero) * 100, 2))
print("Scale positive weight:", round(scale_pos_weight, 6))

# --------------------------------------------------
# 5. TRAIN FINAL CLASSIFIER
# --------------------------------------------------

print("\n5. TRAINING FINAL ZERO-SALES CLASSIFIER")

classifier = xgb.XGBClassifier(
    objective="binary:logistic",
    eval_metric="aucpr",
    tree_method="hist",
    enable_categorical=True,
    n_estimators=86,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=2
)

classifier.fit(X, y_zero, verbose=False)

classifier.save_model(CLASSIFIER_PATH)

print("Classifier saved:", CLASSIFIER_PATH)
print("Estimators:", classifier.n_estimators)

# --------------------------------------------------
# 6. SAVE FEATURE IMPORTANCE
# --------------------------------------------------

importance = pd.DataFrame({
    "feature": FEATURE_COLUMNS,
    "regressor_importance": regressor.feature_importances_,
    "classifier_importance": classifier.feature_importances_
})

importance = importance.sort_values(
    "regressor_importance",
    ascending=False
)

importance.to_csv(
    MODEL_DIR / "final_model_feature_importance.csv",
    index=False
)

# --------------------------------------------------
# 7. SAVE MODEL METADATA
# --------------------------------------------------

metadata = {
    "project": "DemandIQ",
    "training_rows": int(len(X)),
    "training_start": str(df["date"].min().date()),
    "training_end": str(df["date"].max().date()),
    "feature_count": len(FEATURE_COLUMNS),
    "features": FEATURE_COLUMNS,
    "categorical_columns": CATEGORICAL_COLUMNS,
    "regressor": {
        "model": "XGBRegressor",
        "n_estimators": 150,
        "max_depth": 8,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0
    },
    "classifier": {
        "model": "XGBClassifier",
        "n_estimators": 86,
        "max_depth": 8,
        "learning_rate": 0.05,
        "scale_pos_weight": scale_pos_weight,
        "zero_sales_records": zero_count,
        "positive_sales_records": positive_count
    },
    "zero_probability_threshold": 0.60,
    "threshold_status": "provisional_from_five_window_backtest"
}

with open(MODEL_DIR / "final_model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)

print("\n6. FINAL MODEL ARTIFACTS")
print("Regressor:", REGRESSOR_PATH)
print("Classifier:", CLASSIFIER_PATH)
print("Feature importance:", MODEL_DIR / "final_model_feature_importance.csv")
print("Metadata:", MODEL_DIR / "final_model_metadata.json")

print("\nTOP 15 REGRESSOR FEATURES")
print(importance.head(15).to_string(index=False))

print("\nFINAL MODEL TRAINING COMPLETED")
