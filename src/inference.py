"""Inference service helpers used by API and dashboard."""

from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache

import joblib
import pandas as pd

from src import config
from src.pricing import recommend_price


@lru_cache(maxsize=1)
def load_artifacts() -> dict:
    return {
        "forecast_model": joblib.load(config.FORECAST_MODEL_PATH),
        "baseline_model": joblib.load(config.BASELINE_MODEL_PATH),
        "metadata": joblib.load(config.METADATA_PATH),
        "elasticity": joblib.load(config.ELASTICITY_PATH),
    }


def predict_and_recommend(payload: dict) -> dict:
    artifacts = load_artifacts()
    model = artifacts["forecast_model"]

    features = pd.DataFrame([payload])
    forecast_qty = float(model.predict(features)[0])

    elasticity_map = artifacts["elasticity"]["per_product"]
    default_elast = artifacts["elasticity"]["default"]
    product_id = str(payload[config.PRODUCT_COL])
    elast = float(elasticity_map.get(product_id, default_elast))

    rec = recommend_price(
        product_id=product_id,
        forecast_qty=max(forecast_qty, 0.0),
        current_price=float(payload[config.PRICE_COL]),
        unit_cost=float(payload[config.COST_COL]),
        elasticity=elast,
    )

    return {
        "forecast_quantity": round(forecast_qty, 3),
        "pricing_recommendation": asdict(rec),
    }