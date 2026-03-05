"""Model training entrypoint for demand forecasting and price elasticity."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src import config
from src.features import add_time_features, load_data, train_valid_split


@dataclass
class TrainMetrics:
    model_name: str
    mae: float
    rmse: float
    r2: float


def evaluate(y_true: pd.Series, y_pred: np.ndarray, model_name: str) -> TrainMetrics:
    mse = mean_squared_error(y_true, y_pred)
    return TrainMetrics(
        model_name=model_name,
        mae=float(mean_absolute_error(y_true, y_pred)),
        rmse=float(np.sqrt(mse)),
        r2=float(r2_score(y_true, y_pred)),
    )


def fit_forecasting_models(df: pd.DataFrame) -> tuple[Pipeline, Pipeline, dict]:
    bundle = add_time_features(df)
    train_df, valid_df = train_valid_split(bundle.dataframe)

    all_features = bundle.feature_cols + bundle.categorical_cols

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), bundle.feature_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), bundle.categorical_cols),
        ]
    )

    xgb_model = Pipeline(
        steps=[
            ("prep", preprocessor),
            (
                "regressor",
                XGBRegressor(
                    n_estimators=500,
                    learning_rate=0.05,
                    max_depth=6,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=42,
                    objective="reg:squarederror",
                ),
            ),
        ]
    )

    linear_model = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )

    x_train = train_df[all_features]
    y_train = train_df[config.TARGET_COL]
    x_valid = valid_df[all_features]
    y_valid = valid_df[config.TARGET_COL]

    xgb_model.fit(x_train, y_train)
    linear_model.fit(x_train, y_train)

    xgb_preds = xgb_model.predict(x_valid)
    linear_preds = linear_model.predict(x_valid)

    xgb_metrics = evaluate(y_valid, xgb_preds, "xgboost")
    linear_metrics = evaluate(y_valid, linear_preds, "linear_regression")

    metadata = {
        "features": all_features,
        "metrics": {
            "xgboost": asdict(xgb_metrics),
            "linear_regression": asdict(linear_metrics),
        },
        "train_rows": len(train_df),
        "valid_rows": len(valid_df),
    }

    return xgb_model, linear_model, metadata


def fit_elasticity_model(df: pd.DataFrame) -> dict:
    data = df.copy()
    data = data[(data[config.PRICE_COL] > 0) & (data[config.TARGET_COL] > 0)]

    grouped = (
        data.groupby([config.PRODUCT_COL, config.DATE_COL], as_index=False)[[config.TARGET_COL, config.PRICE_COL]]
        .sum()
        .sort_values([config.PRODUCT_COL, config.DATE_COL])
    )

    grouped["log_q"] = np.log(grouped[config.TARGET_COL])
    grouped["log_p"] = np.log(grouped[config.PRICE_COL])

    elasticities: dict[str, float] = {}
    fallback_vals: list[float] = []

    for product_id, subset in grouped.groupby(config.PRODUCT_COL):
        if subset["log_p"].nunique() < 2 or len(subset) < 8:
            continue

        x = subset[["log_p"]].values
        y = subset["log_q"].values
        lr = LinearRegression().fit(x, y)
        elasticity = float(lr.coef_[0])
        if np.isfinite(elasticity):
            elasticities[str(product_id)] = elasticity
            fallback_vals.append(elasticity)

    default_elasticity = float(np.median(fallback_vals)) if fallback_vals else -1.15

    return {
        "per_product": elasticities,
        "default": default_elasticity,
    }


def main(dataset_path: str | None = None) -> None:
    df = load_data(dataset_path)
    xgb_model, linear_model, metadata = fit_forecasting_models(df)
    elasticity = fit_elasticity_model(df)

    joblib.dump(xgb_model, config.FORECAST_MODEL_PATH)
    joblib.dump(linear_model, config.BASELINE_MODEL_PATH)
    joblib.dump(metadata, config.METADATA_PATH)
    joblib.dump(elasticity, config.ELASTICITY_PATH)

    print("Training complete")
    print("XGBoost metrics:", metadata["metrics"]["xgboost"])
    print("Linear metrics:", metadata["metrics"]["linear_regression"])
    print(f"Stored elasticity for {len(elasticity['per_product'])} products")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train demand forecasting and pricing models.")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Optional path to dataset csv. Defaults to data/raw/retail_sales.csv",
    )
    args = parser.parse_args()
    main(args.dataset)