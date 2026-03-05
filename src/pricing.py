"""Pricing recommendation utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PricingRecommendation:
    product_id: str
    current_price: float
    suggested_price: float
    expected_demand: float
    expected_revenue: float
    expected_margin: float
    elasticity_used: float


def demand_at_price(base_demand: float, current_price: float, new_price: float, elasticity: float) -> float:
    if current_price <= 0 or new_price <= 0:
        return max(base_demand, 0.0)
    ratio = new_price / current_price
    demand = base_demand * (ratio ** elasticity)
    return float(max(demand, 0.0))


def recommend_price(
    product_id: str,
    forecast_qty: float,
    current_price: float,
    unit_cost: float,
    elasticity: float,
    max_change: float = 0.2,
) -> PricingRecommendation:
    floor = current_price * (1 - max_change)
    ceiling = current_price * (1 + max_change)

    candidates = np.linspace(floor, ceiling, num=17)
    best = None

    for p in candidates:
        est_q = demand_at_price(forecast_qty, current_price, float(p), elasticity)
        revenue = p * est_q
        margin = (p - unit_cost) * est_q
        score = revenue + (0.15 * margin)

        candidate = {
            "price": float(p),
            "qty": est_q,
            "revenue": float(revenue),
            "margin": float(margin),
            "score": float(score),
        }
        if best is None or candidate["score"] > best["score"]:
            best = candidate

    assert best is not None

    return PricingRecommendation(
        product_id=str(product_id),
        current_price=float(current_price),
        suggested_price=best["price"],
        expected_demand=best["qty"],
        expected_revenue=best["revenue"],
        expected_margin=best["margin"],
        elasticity_used=float(elasticity),
    )