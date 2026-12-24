from pathlib import Path
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parent.parent
FORECAST_DIR = ROOT / "models/xgboost/kaggle_test_forecasts"
METRICS_FILE = ROOT / "models/xgboost/multi_window_backtest/pooled_metrics.csv"

THRESHOLDS = [0.50, 0.60, 0.70]
DEFAULT_THRESHOLD = 0.60

app = FastAPI(
    title="DemandIQ API",
    description="AI-powered retail sales forecasting and demand prediction",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=3)
def load_forecast(threshold: float):
    if threshold not in THRESHOLDS:
        raise ValueError("Unsupported threshold")

    path = FORECAST_DIR / f"threshold_{threshold:.2f}.parquet"

    if not path.exists():
        raise FileNotFoundError(f"Forecast file not found: {path}")

    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_metrics():
    if not METRICS_FILE.exists():
        raise FileNotFoundError("Backtesting metrics file not found")

    return pd.read_csv(METRICS_FILE)


def clean_records(df):
    return df.astype(object).where(pd.notna(df), None).to_dict("records")


@app.get("/")
def root():
    return {
        "project": "DemandIQ",
        "message": "AI-Powered Sales Forecasting API",
        "documentation": "/docs",
        "health": "/health"
    }


@app.get("/health")
def health():
    checks = {}

    for threshold in THRESHOLDS:
        path = FORECAST_DIR / f"threshold_{threshold:.2f}.parquet"
        checks[f"forecast_{threshold:.2f}"] = path.exists()

    checks["backtest_metrics"] = METRICS_FILE.exists()
    checks["all_ready"] = all(checks.values())

    return {
        "status": "healthy" if checks["all_ready"] else "degraded",
        "project": "DemandIQ",
        "checks": checks
    }


@app.get("/api/metadata")
def metadata():
    return {
        "project": "DemandIQ",
        "training_rows": 3000888,
        "training_period": {
            "start": "2013-01-01",
            "end": "2017-08-15"
        },
        "feature_count": 30,
        "regressor": "XGBRegressor",
        "classifier": "XGBClassifier",
        "thresholds": THRESHOLDS,
        "default_threshold": DEFAULT_THRESHOLD,
        "threshold_status": "Provisional from five-window backtest",
        "forecast_period": {
            "start": "2017-08-16",
            "end": "2017-08-31"
        }
    }


@app.get("/api/summary")
def summary(
    threshold: float = Query(DEFAULT_THRESHOLD),
    store_nbr: int | None = None,
    family: str | None = None
):
    try:
        df = load_forecast(threshold)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if store_nbr is not None:
        df = df[df["store_nbr"] == store_nbr]

    if family:
        df = df[df["family"].str.upper() == family.upper()]

    if df.empty:
        raise HTTPException(status_code=404, detail="No forecast records found")

    return {
        "threshold": threshold,
        "records": int(len(df)),
        "total_predicted_sales": round(float(df["predicted_unit_sales"].sum()), 2),
        "average_predicted_sales": round(float(df["predicted_unit_sales"].mean()), 2),
        "zero_predictions": int((df["predicted_unit_sales"] == 0).sum()),
        "zero_prediction_percentage": round(
            float((df["predicted_unit_sales"] == 0).mean() * 100), 2
        ),
        "maximum_prediction": round(float(df["predicted_unit_sales"].max()), 2),
        "stores": int(df["store_nbr"].nunique()),
        "families": int(df["family"].nunique()),
        "forecast_start": str(df["date"].min().date()),
        "forecast_end": str(df["date"].max().date())
    }


@app.get("/api/forecast")
def forecast(
    threshold: float = Query(DEFAULT_THRESHOLD),
    store_nbr: int | None = None,
    family: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    limit: int = Query(5000, ge=1, le=28512)
):
    try:
        df = load_forecast(threshold).copy()
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if store_nbr is not None:
        df = df[df["store_nbr"] == store_nbr]

    if family:
        df = df[df["family"].str.upper() == family.upper()]

    try:
        if start_date:
            df = df[df["date"] >= pd.Timestamp(start_date)]
        if end_date:
            df = df[df["date"] <= pd.Timestamp(end_date)]
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid date format")

    df = df.sort_values(["date", "store_nbr", "family"]).head(limit)

    columns = [
        "id", "date", "store_nbr", "family", "city",
        "total_promotions", "raw_regression_prediction",
        "zero_probability", "predicted_unit_sales", "threshold"
    ]

    df["date"] = df["date"].dt.strftime("%Y-%m-%d")

    return {
        "count": len(df),
        "threshold": threshold,
        "data": clean_records(df[columns])
    }


@app.get("/api/daily")
def daily(
    threshold: float = Query(DEFAULT_THRESHOLD),
    store_nbr: int | None = None,
    family: str | None = None
):
    try:
        df = load_forecast(threshold)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if store_nbr is not None:
        df = df[df["store_nbr"] == store_nbr]

    if family:
        df = df[df["family"].str.upper() == family.upper()]

    result = (
        df.groupby("date")
        .agg(
            predicted_sales=("predicted_unit_sales", "sum"),
            average_sales=("predicted_unit_sales", "mean"),
            zero_predictions=("predicted_unit_sales", lambda x: int((x == 0).sum())),
            records=("id", "count")
        )
        .reset_index()
        .sort_values("date")
    )

    result["date"] = result["date"].dt.strftime("%Y-%m-%d")

    return {
        "threshold": threshold,
        "data": clean_records(result)
    }


@app.get("/api/filters")
def filters():
    try:
        df = load_forecast(DEFAULT_THRESHOLD)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return {
        "stores": sorted(int(x) for x in df["store_nbr"].unique()),
        "families": sorted(str(x) for x in df["family"].unique()),
        "cities": sorted(str(x) for x in df["city"].unique()),
        "thresholds": THRESHOLDS
    }


@app.get("/api/metrics")
def metrics():
    try:
        df = load_metrics()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return {
        "source": "Five-window pooled recursive backtesting",
        "metrics": clean_records(df)
    }


@app.get("/api/metrics/comparison")
def metrics_comparison():
    try:
        df = load_metrics()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    columns = [
        "strategy", "MAE", "RMSE", "RMSLE",
        "WAPE_pct", "bias", "zero_precision",
        "zero_recall", "zero_F1"
    ]

    return {
        "source": "Five-window pooled backtesting",
        "lower_is_better": ["MAE", "RMSE", "RMSLE", "WAPE_pct"],
        "higher_is_better": ["zero_precision", "zero_recall", "zero_F1"],
        "data": clean_records(df[columns])
    }


@app.get("/api/products")
def product_analytics(threshold: float = Query(DEFAULT_THRESHOLD)):
    try:
        df = load_forecast(threshold)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    result = (
        df.groupby("family")
        .agg(
            predicted_sales=("predicted_unit_sales", "sum"),
            average_sales=("predicted_unit_sales", "mean"),
            zero_predictions=("predicted_unit_sales", lambda x: int((x == 0).sum())),
            records=("id", "count"),
            stores=("store_nbr", "nunique"),
            total_promotions=("total_promotions", "sum")
        )
        .reset_index()
        .sort_values("predicted_sales", ascending=False)
    )

    return {
        "threshold": threshold,
        "data": clean_records(result.round(2))
    }


@app.get("/api/stores")
def store_analytics(threshold: float = Query(DEFAULT_THRESHOLD)):
    try:
        df = load_forecast(threshold)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    result = (
        df.groupby("store_nbr")
        .agg(
            city=("city", "first"),
            predicted_sales=("predicted_unit_sales", "sum"),
            average_sales=("predicted_unit_sales", "mean"),
            zero_predictions=("predicted_unit_sales", lambda x: int((x == 0).sum())),
            records=("id", "count"),
            families=("family", "nunique"),
            total_promotions=("total_promotions", "sum")
        )
        .reset_index()
        .sort_values("predicted_sales", ascending=False)
    )

    result.insert(0, "rank", range(1, len(result) + 1))

    return {
        "threshold": threshold,
        "data": clean_records(result.round(2))
    }
