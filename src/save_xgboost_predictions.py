import pandas as pd
import xgboost as xgb
from pathlib import Path

print("=" * 75)
print("DEMANDIQ - RECOVER VALIDATION PREDICTIONS")
print("=" * 75)

# Paths
model_path = Path("models/xgboost/demandiq_xgboost.json")
validation_path = Path(
    "data/processed/xgboost/validation_model.parquet"
)
output_path = Path(
    "models/xgboost/validation_predictions.parquet"
)

# Load validation data
print("\n1. Loading validation dataset")

validation = pd.read_parquet(validation_path)

print("Validation records:", len(validation))

# Load saved model
print("\n2. Loading saved XGBoost model")

model = xgb.XGBRegressor()
model.load_model(model_path)

print("Model loaded successfully")

# Prepare features
target = "total_sales"

X_val = validation.drop(columns=[target]).copy()

categorical_features = [
    "store_nbr",
    "family",
    "city",
    "state",
    "store_type"
]

# Match the exact categorical definitions used during training
for col in categorical_features:
    X_val[col] = pd.Categorical(
        X_val[col].astype(str),
        categories=sorted(
            validation[col].astype(str).unique().tolist()
        )
    )
# Predict
print("\n3. Generating predictions")

predictions = model.predict(X_val)

predictions = predictions.clip(min=0)

# Reconstruct dates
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

prediction_df["predicted_sales"] = predictions

prediction_df = prediction_df[
    [
        "date",
        "store_nbr",
        "family",
        "total_sales",
        "predicted_sales"
    ]
]

# Save
prediction_df.to_parquet(
    output_path,
    index=False,
    compression="snappy"
)

print("\n4. PREDICTIONS SAVED SUCCESSFULLY")
print("Records:", len(prediction_df))
print("Output:", output_path)

print("\nSample predictions:")
print(prediction_df.head(10).to_string(index=False))

print("\n" + "=" * 75)
print("RECOVERY COMPLETED")
print("=" * 75)