"""
ML demand forecasting module.

Trains a Random Forest model per SKU using engineered time-series features.
Outputs point forecasts and prediction intervals via quantile regression.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import LabelEncoder


FEATURE_COLS = [
    "day_of_week", "month", "day_of_year", "week_of_year", "year", "is_promo",
    "lag_1", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_14", "rolling_mean_28",
    "rolling_std_7", "rolling_std_14", "rolling_std_28",
]


class DemandForecaster:
    """Per-SKU Random Forest demand forecaster with uncertainty estimation."""

    def __init__(self, n_estimators: int = 200, random_state: int = 42):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.models: dict[str, RandomForestRegressor] = {}
        self.metrics: dict[str, dict] = {}

    def fit(self, df: pd.DataFrame, test_fraction: float = 0.2) -> dict[str, dict]:
        """Train one RF model per SKU; return train/test metrics."""
        for sku, group in df.groupby("sku"):
            group = group.sort_values("date").reset_index(drop=True)
            split = int(len(group) * (1 - test_fraction))

            X = group[FEATURE_COLS].astype(float)
            y = group["demand"].astype(float)

            X_train, X_test = X.iloc[:split], X.iloc[split:]
            y_train, y_test = y.iloc[:split], y.iloc[split:]

            model = RandomForestRegressor(
                n_estimators=self.n_estimators,
                max_features="sqrt",
                min_samples_leaf=5,
                random_state=self.random_state,
                n_jobs=-1,
            )
            model.fit(X_train, y_train)

            preds = model.predict(X_test)
            mae = mean_absolute_error(y_test, preds)
            rmse = mean_squared_error(y_test, preds) ** 0.5
            mape = np.mean(np.abs((y_test - preds) / np.maximum(y_test, 1))) * 100

            self.models[sku] = model
            self.metrics[sku] = {
                "mae": round(mae, 2),
                "rmse": round(rmse, 2),
                "mape_pct": round(mape, 2),
                "train_size": split,
                "test_size": len(X_test),
            }

        return self.metrics

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return predictions with per-tree std as uncertainty estimate."""
        results = []
        for sku, group in df.groupby("sku"):
            if sku not in self.models:
                raise ValueError(f"SKU {sku} not seen during training.")
            model = self.models[sku]
            X = group[FEATURE_COLS].astype(float)

            # Point forecast
            point = model.predict(X)

            # Uncertainty from individual tree predictions
            tree_preds = np.array([tree.predict(X) for tree in model.estimators_])
            std = tree_preds.std(axis=0)

            group = group.copy()
            group["forecast"] = np.maximum(point, 0).round().astype(int)
            group["forecast_std"] = std.round(2)
            group["forecast_low"] = np.maximum(point - 1.645 * std, 0).round().astype(int)
            group["forecast_high"] = (point + 1.645 * std).round().astype(int)
            results.append(group)

        return pd.concat(results).sort_values(["sku", "date"]).reset_index(drop=True)

    def feature_importance(self) -> pd.DataFrame:
        """Return average feature importance across all SKU models."""
        rows = []
        for sku, model in self.models.items():
            imp = dict(zip(FEATURE_COLS, model.feature_importances_))
            imp["sku"] = sku
            rows.append(imp)
        df = pd.DataFrame(rows)
        mean_imp = df[FEATURE_COLS].mean().sort_values(ascending=False)
        return mean_imp.reset_index().rename(columns={"index": "feature", 0: "importance"})
