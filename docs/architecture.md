# DemandIQ – System Architecture

```mermaid
flowchart TD
    A["Kaggle Retail Sales Dataset"] --> B["Data Validation & Exploration"]
    B --> C["Feature Engineering – Python"]
    C --> D["Databricks Medallion Architecture"]
    D --> E["Bronze Layer – Raw Data"]
    E --> F["Silver Layer – Cleaned & Enriched Data"]
    F --> G["Gold Layer – Analytics & Features"]
    G --> H["XGBoost Regression Model"]
    G --> I["Zero-Sales Classification Model"]
    H --> J["Recursive Multi-Day Forecasting"]
    I --> J
    J --> K["Forecast Outputs"]
    K --> L["FastAPI REST API"]
    L --> M["React Dashboard"]
    N["MLflow – Experiment Tracking"] -.-> H
    N -.-> I
```
