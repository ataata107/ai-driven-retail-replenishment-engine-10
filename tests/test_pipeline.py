"""
Unit and integration tests for the retail replenishment pipeline.
"""

import numpy as np
import pandas as pd
import pytest

from src.data_generator import generate_demand, add_lag_features
from src.demand_forecaster import DemandForecaster
from src.inventory_optimizer import (
    InventoryOptimizer, CostParams, compute_eoq, compute_safety_stock
)
from src.supply_chain_simulator import SupplyChainSimulator, simulate_sku


# ------------------------------------------------------------------ #
# Data generator tests                                                #
# ------------------------------------------------------------------ #

def test_generate_demand_shape():
    df = generate_demand(periods=60, seed=0)
    assert len(df) == 60 * 5
    assert set(df["sku"].unique()) == {"SKU_A", "SKU_B", "SKU_C", "SKU_D", "SKU_E"}


def test_generate_demand_non_negative():
    df = generate_demand(periods=90, seed=1)
    assert (df["demand"] >= 0).all()


def test_add_lag_features_drops_nan():
    df = generate_demand(periods=60, seed=2)
    feat_df = add_lag_features(df, lags=[1, 7])
    assert feat_df["lag_7"].isna().sum() == 0


def test_lag_feature_consistency():
    df = generate_demand(periods=50, seed=3)
    feat_df = add_lag_features(df, lags=[1])
    sku_df = feat_df[feat_df["sku"] == "SKU_A"].sort_values("date").reset_index(drop=True)
    # lag_1 on row i should equal demand on row i-1 within the same SKU
    for i in range(1, len(sku_df)):
        expected = sku_df.loc[i - 1, "demand"]
        actual = sku_df.loc[i, "lag_1"]
        assert expected == pytest.approx(actual, abs=1e-6)


# ------------------------------------------------------------------ #
# EOQ / safety stock tests                                            #
# ------------------------------------------------------------------ #

def test_eoq_formula():
    # Classic example: D=1000, K=50, h=5 -> EOQ = sqrt(2*1000*50/5) = ~141.4
    eoq = compute_eoq(annual_demand=1000, order_cost=50, holding_cost_annual=5)
    assert abs(eoq - 141.42) < 1.0


def test_eoq_zero_demand():
    assert compute_eoq(0, 50, 5) == pytest.approx(1.0)


def test_safety_stock_increases_with_variability():
    ss_low = compute_safety_stock(demand_std_daily=5, lead_time_days=5, service_level=0.95)
    ss_high = compute_safety_stock(demand_std_daily=20, lead_time_days=5, service_level=0.95)
    assert ss_high > ss_low


def test_safety_stock_increases_with_service_level():
    ss_90 = compute_safety_stock(demand_std_daily=10, lead_time_days=5, service_level=0.90)
    ss_99 = compute_safety_stock(demand_std_daily=10, lead_time_days=5, service_level=0.99)
    assert ss_99 > ss_90


# ------------------------------------------------------------------ #
# Forecaster tests                                                    #
# ------------------------------------------------------------------ #

def test_forecaster_trains_all_skus():
    df = generate_demand(periods=120, seed=0)
    feat_df = add_lag_features(df, lags=[1, 7, 14, 28])
    forecaster = DemandForecaster(n_estimators=10, random_state=0)
    metrics = forecaster.fit(feat_df, test_fraction=0.2)
    assert set(metrics.keys()) == {"SKU_A", "SKU_B", "SKU_C", "SKU_D", "SKU_E"}


def test_forecaster_metrics_reasonable():
    df = generate_demand(periods=200, seed=0)
    feat_df = add_lag_features(df, lags=[1, 7, 14, 28])
    forecaster = DemandForecaster(n_estimators=20, random_state=0)
    metrics = forecaster.fit(feat_df, test_fraction=0.2)
    for sku, m in metrics.items():
        assert m["mape_pct"] < 50, f"{sku} MAPE too high: {m['mape_pct']}"
        assert m["mae"] >= 0


def test_forecaster_predictions_non_negative():
    df = generate_demand(periods=120, seed=0)
    feat_df = add_lag_features(df, lags=[1, 7, 14, 28])
    forecaster = DemandForecaster(n_estimators=10, random_state=0)
    forecaster.fit(feat_df, test_fraction=0.2)
    preds = forecaster.predict(feat_df)
    assert (preds["forecast"] >= 0).all()
    assert (preds["forecast_low"] >= 0).all()


def test_forecaster_raises_on_unknown_sku():
    df = generate_demand(periods=120, seed=0)
    feat_df = add_lag_features(df, lags=[1, 7, 14, 28])
    forecaster = DemandForecaster(n_estimators=10, random_state=0)
    forecaster.fit(feat_df, test_fraction=0.2)

    unknown = feat_df.copy()
    unknown["sku"] = "SKU_UNKNOWN"
    with pytest.raises(ValueError, match="SKU_UNKNOWN"):
        forecaster.predict(unknown)


# ------------------------------------------------------------------ #
# Optimizer tests                                                     #
# ------------------------------------------------------------------ #

def test_optimizer_produces_policy_for_each_sku():
    df = generate_demand(periods=120, seed=0)
    feat_df = add_lag_features(df, lags=[1, 7, 14, 28])
    forecaster = DemandForecaster(n_estimators=10, random_state=0)
    forecaster.fit(feat_df)
    forecast_df = forecaster.predict(feat_df)
    optimizer = InventoryOptimizer(lead_time_days=5, service_level=0.95)
    policies = optimizer.optimize(forecast_df)
    assert len(policies) == 5


def test_optimizer_reorder_point_positive():
    df = generate_demand(periods=120, seed=0)
    feat_df = add_lag_features(df, lags=[1, 7, 14, 28])
    forecaster = DemandForecaster(n_estimators=10, random_state=0)
    forecaster.fit(feat_df)
    forecast_df = forecaster.predict(feat_df)
    optimizer = InventoryOptimizer(lead_time_days=5, service_level=0.95)
    policies = optimizer.optimize(forecast_df)
    for sku, p in policies.items():
        assert p.reorder_point > 0, f"{sku} reorder point must be positive"
        assert p.order_up_to > p.reorder_point, f"{sku} S must exceed s"
        assert p.safety_stock >= 0


# ------------------------------------------------------------------ #
# Simulator tests                                                     #
# ------------------------------------------------------------------ #

def test_simulation_fill_rate_bounded():
    df = generate_demand(periods=120, seed=0)
    feat_df = add_lag_features(df, lags=[1, 7, 14, 28])
    forecaster = DemandForecaster(n_estimators=10, random_state=0)
    forecaster.fit(feat_df)
    forecast_df = forecaster.predict(feat_df)
    optimizer = InventoryOptimizer(lead_time_days=5, service_level=0.95)
    policies = optimizer.optimize(forecast_df)

    simulator = SupplyChainSimulator()
    sim_df = simulator.run(df, policies, sim_days=60, seed=0)

    assert (sim_df["fill_rate"] >= 0).all()
    assert (sim_df["fill_rate"] <= 1).all()
    assert (sim_df["service_level"] >= 0).all()
    assert (sim_df["service_level"] <= 1).all()


def test_simulation_costs_non_negative():
    df = generate_demand(periods=120, seed=0)
    feat_df = add_lag_features(df, lags=[1, 7, 14, 28])
    forecaster = DemandForecaster(n_estimators=10, random_state=0)
    forecaster.fit(feat_df)
    forecast_df = forecaster.predict(feat_df)
    optimizer = InventoryOptimizer(lead_time_days=5, service_level=0.95)
    policies = optimizer.optimize(forecast_df)

    simulator = SupplyChainSimulator()
    sim_df = simulator.run(df, policies, sim_days=60, seed=0)

    assert (sim_df["total_cost"] >= 0).all()
    assert (sim_df["total_holding_cost"] >= 0).all()
    assert (sim_df["total_stockout_cost"] >= 0).all()


def test_simulate_sku_units_balance():
    """Sold + stockout units == total demand."""
    df = generate_demand(periods=120, seed=0)
    feat_df = add_lag_features(df, lags=[1, 7, 14, 28])
    forecaster = DemandForecaster(n_estimators=10, random_state=0)
    forecaster.fit(feat_df)
    forecast_df = forecaster.predict(feat_df)
    optimizer = InventoryOptimizer(lead_time_days=5, service_level=0.95)
    policies = optimizer.optimize(forecast_df)

    sku = "SKU_A"
    demand_series = df[df["sku"] == sku].sort_values("date")["demand"].values[-60:]
    result = simulate_sku(demand_series, policies[sku], seed=0)
    assert result.total_units_sold + result.total_stockout_units == result.total_demand
