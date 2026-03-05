"""Configuration values for training and serving."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "retail_sales.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

FORECAST_MODEL_PATH = MODEL_DIR / "forecast_xgb.joblib"
BASELINE_MODEL_PATH = MODEL_DIR / "forecast_linear.joblib"
METADATA_PATH = MODEL_DIR / "metadata.joblib"
ELASTICITY_PATH = MODEL_DIR / "elasticity.joblib"

DATE_COL = "date"
TARGET_COL = "quantity"
PRICE_COL = "price"
PRODUCT_COL = "product_id"
COST_COL = "unit_cost"