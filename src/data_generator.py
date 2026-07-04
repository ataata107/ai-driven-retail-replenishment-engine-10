"""
Synthetic retail demand data generator.

Generates realistic multi-SKU demand time series with:
- Baseline demand with trend
- Weekly and annual seasonality
- Promotional spikes
- Gaussian noise
"""

import numpy as np
import pandas as pd


SKU_CONFIGS = {
    "SKU_A": {"base": 120, "trend": 0.02, "weekly_amp": 0.25, "annual_amp": 0.40, "promo_prob": 0.04, "promo_lift": 1.8},
    "SKU_B": {"base": 55,  "trend": 0.01, "weekly_amp": 0.15, "annual_amp": 0.20, "promo_prob": 0.06, "promo_lift": 2.1},
    "SKU_C": {"base": 200, "trend": 0.03, "weekly_amp": 0.30, "annual_amp": 0.55, "promo_prob": 0.03, "promo_lift": 1.5},
    "SKU_D": {"base": 35,  "trend": 0.00, "weekly_amp": 0.10, "annual_amp": 0.10, "promo_prob": 0.02, "promo_lift": 1.3},
    "SKU_E": {"base": 80,  "trend": 0.015,"weekly_amp": 0.20, "annual_amp": 0.35, "promo_prob": 0.05, "promo_lift": 1.9},
}

WEEKLY_PATTERN = np.array([0.85, 0.90, 1.00, 1.05, 1.15, 1.30, 0.75])  # Mon–Sun


def generate_demand(
    start: str = "2023-01-01",
    periods: int = 730,
    seed: int = 42,
) -> pd.DataFrame:
    """Return a DataFrame with daily demand for each SKU."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, periods=periods, freq="D")

    records = []
    for sku, cfg in SKU_CONFIGS.items():
        base = cfg["base"]
        trend_rate = cfg["trend"]
        w_amp = cfg["weekly_amp"]
        a_amp = cfg["annual_amp"]
        promo_prob = cfg["promo_prob"]
        promo_lift = cfg["promo_lift"]

        for i, date in enumerate(dates):
            t = i / 365.0
            trend = 1.0 + trend_rate * t

            # Weekly seasonality
            dow = date.dayofweek
            weekly = 1.0 + w_amp * (WEEKLY_PATTERN[dow] - 1.0)

            # Annual seasonality (peaks in December, dips in January)
            annual = 1.0 + a_amp * np.sin(2 * np.pi * (date.dayofyear / 365.0) - np.pi / 2)

            # Promotional spike
            promo = promo_lift if rng.random() < promo_prob else 1.0

            mu = base * trend * weekly * annual * promo
            noise_std = max(mu * 0.12, 1.0)
            demand = max(0, int(rng.normal(mu, noise_std)))

            records.append({
                "date": date,
                "sku": sku,
                "demand": demand,
                "is_promo": promo > 1.0,
                "day_of_week": dow,
                "month": date.month,
                "day_of_year": date.dayofyear,
                "week_of_year": date.isocalendar().week,
                "year": date.year,
            })

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["sku", "date"]).reset_index(drop=True)


def add_lag_features(df: pd.DataFrame, lags: list[int] = [1, 7, 14, 28]) -> pd.DataFrame:
    """Add lag and rolling features per SKU for model training."""
    df = df.copy().sort_values(["sku", "date"])
    for lag in lags:
        df[f"lag_{lag}"] = df.groupby("sku")["demand"].shift(lag)

    for window in [7, 14, 28]:
        df[f"rolling_mean_{window}"] = (
            df.groupby("sku")["demand"]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
        )
        df[f"rolling_std_{window}"] = (
            df.groupby("sku")["demand"]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).std().fillna(0))
        )

    return df.dropna(subset=[f"lag_{max(lags)}"]).reset_index(drop=True)
