"""Create synthetic retail data for a quick demo."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def build_dataset(output_path: str = "data/raw/retail_sales.csv") -> None:
    rng = np.random.default_rng(42)
    dates = pd.date_range(start="2023-01-01", end="2025-12-31", freq="D")
    products = [f"SKU_{i:03d}" for i in range(101, 131)]

    rows = []
    for product in products:
        base_price = rng.uniform(10, 80)
        elasticity = -rng.uniform(0.6, 2.1)
        base_demand = rng.uniform(20, 250)
        unit_cost = base_price * rng.uniform(0.45, 0.75)

        for d in dates:
            season = 1.0 + 0.18 * np.sin(2 * np.pi * d.timetuple().tm_yday / 365)
            weekend = 1.12 if d.weekday() >= 5 else 1.0
            promo = 1 if rng.random() < 0.08 else 0
            promo_mult = 1.2 if promo else 1.0

            noise = rng.normal(0, 0.08)
            price = base_price * (1 + rng.normal(0, 0.07))
            price = max(price, 1.0)

            demand = base_demand * season * weekend * promo_mult * ((price / base_price) ** elasticity)
            demand = demand * (1 + noise)
            quantity = max(int(round(demand)), 0)

            rows.append(
                {
                    "date": d.date().isoformat(),
                    "product_id": product,
                    "price": round(float(price), 2),
                    "unit_cost": round(float(unit_cost), 2),
                    "quantity": quantity,
                    "promo_flag": promo,
                }
            )

    df = pd.DataFrame(rows)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Wrote {len(df)} rows to {output_path}")


if __name__ == "__main__":
    build_dataset()