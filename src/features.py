"""Feature engineering for demand forecasting and elasticity modeling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from src import config


@dataclass
class FeatureBundle:
    dataframe: pd.DataFrame
    feature_cols: List[str]
    categorical_cols: List[str]


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    lowered = {c: c.strip().lower() for c in df.columns}
    df = df.rename(columns=lowered).copy()

    aliases: Dict[str, str] = {
        "order_date": config.DATE_COL,
        "transaction_date": config.DATE_COL,
        "sales_date": config.DATE_COL,
        "qty": config.TARGET_COL,
        "sales_qty": config.TARGET_COL,
        "units": config.TARGET_COL,
        "unit_price": config.PRICE_COL,
        "sell_price": config.PRICE_COL,
        "sku": config.PRODUCT_COL,
        "item_id": config.PRODUCT_COL,
        "cost": config.COST_COL,
    }
    for src, dest in aliases.items():
        if src in df.columns and dest not in df.columns:
            df = df.rename(columns={src: dest})

    return df


def load_data(path: str | None = None) -> pd.DataFrame:
    dataset_path = path or str(config.RAW_DATA_PATH)
    df = pd.read_csv(dataset_path)
    df = _normalize_columns(df)

    required = [config.DATE_COL, config.TARGET_COL, config.PRICE_COL, config.PRODUCT_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Available columns: {list(df.columns)}")

    if config.COST_COL not in df.columns:
        df[config.COST_COL] = df[config.PRICE_COL] * 0.6

    df[config.DATE_COL] = pd.to_datetime(df[config.DATE_COL], errors="coerce")
    df = df.dropna(subset=[config.DATE_COL, config.TARGET_COL, config.PRICE_COL, config.PRODUCT_COL])

    return df


def add_time_features(df: pd.DataFrame) -> FeatureBundle:
    data = df.copy()
    data = data.sort_values([config.PRODUCT_COL, config.DATE_COL])

    dt = data[config.DATE_COL]
    data["year"] = dt.dt.year
    data["month"] = dt.dt.month
    data["weekofyear"] = dt.dt.isocalendar().week.astype(int)
    data["dayofweek"] = dt.dt.dayofweek
    data["quarter"] = dt.dt.quarter
    data["is_weekend"] = (data["dayofweek"] >= 5).astype(int)

    data["lag_1"] = data.groupby(config.PRODUCT_COL)[config.TARGET_COL].shift(1)
    data["lag_7"] = data.groupby(config.PRODUCT_COL)[config.TARGET_COL].shift(7)
    data["rolling_mean_7"] = (
        data.groupby(config.PRODUCT_COL)[config.TARGET_COL]
        .shift(1)
        .rolling(window=7, min_periods=2)
        .mean()
    )
    data["rolling_std_7"] = (
        data.groupby(config.PRODUCT_COL)[config.TARGET_COL]
        .shift(1)
        .rolling(window=7, min_periods=2)
        .std()
    )

    for col in ["lag_1", "lag_7", "rolling_mean_7", "rolling_std_7"]:
        data[col] = data.groupby(config.PRODUCT_COL)[col].transform(lambda x: x.fillna(x.median()))
        data[col] = data[col].fillna(data[col].median())

    data["promo_flag"] = data.get("promo_flag", 0)
    data["promo_flag"] = data["promo_flag"].astype(int)

    feature_cols = [
        config.PRICE_COL,
        "year",
        "month",
        "weekofyear",
        "dayofweek",
        "quarter",
        "is_weekend",
        "lag_1",
        "lag_7",
        "rolling_mean_7",
        "rolling_std_7",
        "promo_flag",
        config.COST_COL,
    ]

    categorical_cols = [config.PRODUCT_COL]

    return FeatureBundle(dataframe=data, feature_cols=feature_cols, categorical_cols=categorical_cols)


def train_valid_split(df: pd.DataFrame, holdout_ratio: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < holdout_ratio < 1:
        raise ValueError("holdout_ratio must be between 0 and 1")

    df = df.sort_values(config.DATE_COL)
    cutoff = int(len(df) * (1 - holdout_ratio))
    train_df = df.iloc[:cutoff].copy()
    valid_df = df.iloc[cutoff:].copy()

    return train_df, valid_df