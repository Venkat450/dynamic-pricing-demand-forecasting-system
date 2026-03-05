"""Dynamic pricing API server."""

from __future__ import annotations

from datetime import datetime

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src import config
from src.inference import predict_and_recommend


app = FastAPI(title="Dynamic Pricing & Demand Forecasting API", version="1.0.0")


class PredictionRequest(BaseModel):
    product_id: str = Field(..., examples=["SKU_101"])
    price: float = Field(..., gt=0)
    unit_cost: float = Field(..., ge=0)
    promo_flag: int = Field(default=0, ge=0, le=1)
    year: int
    month: int = Field(..., ge=1, le=12)
    weekofyear: int = Field(..., ge=1, le=53)
    dayofweek: int = Field(..., ge=0, le=6)
    quarter: int = Field(..., ge=1, le=4)
    is_weekend: int = Field(..., ge=0, le=1)
    lag_1: float = Field(default=0.0, ge=0)
    lag_7: float = Field(default=0.0, ge=0)
    rolling_mean_7: float = Field(default=0.0, ge=0)
    rolling_std_7: float = Field(default=0.0, ge=0)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "time": datetime.utcnow().isoformat() + "Z",
    }


@app.get("/metadata")
def metadata() -> dict:
    import joblib

    return joblib.load(config.METADATA_PATH)


@app.post("/predict")
def predict(request: PredictionRequest) -> dict:
    payload = request.model_dump()
    return predict_and_recommend(payload)