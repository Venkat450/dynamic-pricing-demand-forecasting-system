# Dynamic Pricing & Demand Forecasting System

End-to-end ML project that forecasts product demand and recommends optimal price adjustments to maximize revenue and inventory efficiency.

## Stack
- Python
- XGBoost
- scikit-learn
- FastAPI
- Streamlit
- Docker

## Project Structure
- `src/train.py`: training pipeline (XGBoost + Linear Regression baseline + elasticity model)
- `src/features.py`: data loading, schema normalization, time-series feature engineering
- `src/pricing.py`: elasticity-based pricing recommendation engine
- `api/main.py`: FastAPI serving endpoints
- `dashboard/app.py`: Streamlit simulation dashboard
- `src/generate_sample_data.py`: synthetic retail dataset generator for quick demo

## Dataset
Use a retail dataset with at least these columns:
- `date`
- `product_id`
- `price`
- `quantity`

Optional but supported:
- `unit_cost`
- `promo_flag`

Place your file at `data/raw/retail_sales.csv`.

## Quickstart

### 1) Create environment and install dependencies
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2) (Optional) Generate synthetic sample data
```bash
python -m src.generate_sample_data
```

### 3) Train models
```bash
python -m src.train
```

### 4) Run API
```bash
uvicorn api.main:app --reload
```
API endpoints:
- `GET /health`
- `GET /metadata`
- `POST /predict`

### 5) Run Dashboard
```bash
streamlit run dashboard/app.py
```

## Docker
Build and run both services:
```bash
docker compose up --build
```

- API: `http://localhost:8000`
- Dashboard: `http://localhost:8501`

## Example API Request
```json
{
  "product_id": "SKU_101",
  "price": 20,
  "unit_cost": 12,
  "promo_flag": 0,
  "year": 2026,
  "month": 3,
  "weekofyear": 10,
  "dayofweek": 4,
  "quarter": 1,
  "is_weekend": 0,
  "lag_1": 100,
  "lag_7": 95,
  "rolling_mean_7": 98,
  "rolling_std_7": 12
}
```

## Resume-ready bullets
Dynamic Pricing & Demand Forecasting System | Python, XGBoost, FastAPI
- Built a demand forecasting model using gradient boosting to predict product sales from historical transactions, promotional signals, and seasonal time-series features.
- Developed an elasticity-aware pricing engine and Streamlit simulation dashboard that recommends price changes to optimize revenue and expected margin.