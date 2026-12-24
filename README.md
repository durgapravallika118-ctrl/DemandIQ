# DemandIQ
## AI-Powered Retail Sales Forecasting & Demand Prediction

DemandIQ is an end-to-end machine learning application that predicts retail sales across multiple stores and product families.

### Project Overview

- Dataset: Corporación Favorita Store Sales Forecasting
- Training records: 3,000,888
- Stores: 54
- Product families: 33
- Forecast horizon: 16 days
- Forecast period: August 16–31, 2017

### Architecture

```text
Retail Sales Dataset
        |
        v
Data Validation & Exploration
        |
        v
Feature Engineering (Python)
        |
        v
Databricks Medallion Architecture
   Bronze -> Silver -> Gold
        |
        v
XGBoost Regression + Zero-Sales Classification
        |
        v
Recursive Multi-Day Forecasting
        |
        v
FastAPI REST API
        |
        v
React Dashboard
```
### Technology Stack

- Python, Pandas, NumPy
- XGBoost, Scikit-learn
- MLflow
- Databricks
- FastAPI
- React, Vite, Recharts

### Model Evaluation

Five rolling-origin recursive backtesting windows were used.

| Metric | Threshold 0.60 |
|---|---:|
| WAPE | 15.8955% |
| MAE | 78.3895 |
| RMSE | 362.0455 |
| RMSLE | 0.5474 |
| Zero-sales F1 | 0.8167 |

### Run Backend

From the project root:

uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

API documentation: http://localhost:8000/docs

### Run Frontend

cd frontend
npm install
npm run dev -- --host 0.0.0.0

Dashboard: http://localhost:5173

### Limitations and Future Improvements

- Improve forecasting accuracy.
- Explore LightGBM and CatBoost.
- Add prediction intervals.
- Implement model drift monitoring.
- Optimize frontend bundle size.
- Add automated testing and CI/CD.

### Dataset

Corporación Favorita Grocery Sales Forecasting:

https://www.kaggle.com/competitions/store-sales-time-series-forecasting

---

DemandIQ — Retail Demand Intelligence through Machine Learning
