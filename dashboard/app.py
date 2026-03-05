"""Streamlit dashboard for dynamic pricing simulation."""

from __future__ import annotations

from datetime import date

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config
from src.inference import predict_and_recommend

st.set_page_config(page_title="Dynamic Pricing & Demand Forecasting", layout="wide")

st.title("Dynamic Pricing & Demand Forecasting System")
st.caption("Forecast demand and simulate optimal price recommendations.")

metadata = joblib.load(config.METADATA_PATH)
elasticity = joblib.load(config.ELASTICITY_PATH)

m1, m2, m3 = st.columns(3)
with m1:
    st.metric("XGBoost MAE", f"{metadata['metrics']['xgboost']['mae']:.2f}")
with m2:
    st.metric("XGBoost RMSE", f"{metadata['metrics']['xgboost']['rmse']:.2f}")
with m3:
    st.metric("Products with Elasticity", len(elasticity["per_product"]))

st.divider()

left, right = st.columns([1, 1])

with left:
    st.subheader("Input Controls")
    product_id = st.text_input("Product ID", value="SKU_101")
    current_price = st.number_input("Current Price", min_value=0.5, value=20.0, step=0.5)
    unit_cost = st.number_input("Unit Cost", min_value=0.0, value=12.0, step=0.5)
    promo_flag = st.selectbox("Promotion Active", [0, 1], index=0)

    chosen_date = st.date_input("Forecast Date", value=date.today())
    lag_1 = st.number_input("Lag-1 Demand", min_value=0.0, value=100.0)
    lag_7 = st.number_input("Lag-7 Demand", min_value=0.0, value=95.0)
    rolling_mean_7 = st.number_input("Rolling Mean (7)", min_value=0.0, value=98.0)
    rolling_std_7 = st.number_input("Rolling Std (7)", min_value=0.0, value=12.0)

    run = st.button("Run Forecast + Recommendation", type="primary")

with right:
    st.subheader("Results")
    if run:
        iso = pd.Timestamp(chosen_date).isocalendar()
        payload = {
            "product_id": product_id,
            "price": float(current_price),
            "unit_cost": float(unit_cost),
            "promo_flag": int(promo_flag),
            "year": chosen_date.year,
            "month": chosen_date.month,
            "weekofyear": int(iso.week),
            "dayofweek": chosen_date.weekday(),
            "quarter": (chosen_date.month - 1) // 3 + 1,
            "is_weekend": int(chosen_date.weekday() >= 5),
            "lag_1": float(lag_1),
            "lag_7": float(lag_7),
            "rolling_mean_7": float(rolling_mean_7),
            "rolling_std_7": float(rolling_std_7),
        }

        out = predict_and_recommend(payload)
        rec = out["pricing_recommendation"]

        st.metric("Forecast Quantity", f"{out['forecast_quantity']:.2f}")
        st.metric("Suggested Price", f"${rec['suggested_price']:.2f}", delta=f"{rec['suggested_price'] - rec['current_price']:.2f}")
        st.metric("Expected Revenue", f"${rec['expected_revenue']:.2f}")
        st.metric("Expected Margin", f"${rec['expected_margin']:.2f}")

        xs = [rec["current_price"] * (1 + p / 100) for p in range(-20, 21, 5)]
        ys = []
        e = rec["elasticity_used"]
        base_q = out["forecast_quantity"]
        for p in xs:
            q = base_q * ((p / rec["current_price"]) ** e)
            ys.append(max(q, 0.0) * p)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name="Revenue Curve"))
        fig.add_vline(x=rec["suggested_price"], line_dash="dash", line_color="green")
        fig.update_layout(xaxis_title="Price", yaxis_title="Expected Revenue", height=380)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Set inputs and click the button to run inference.")