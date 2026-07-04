"""
Inventory optimization module.

Computes optimal (s, S) reorder policies using:
- Economic Order Quantity (EOQ) for base order sizing
- Safety stock calibrated to a target service level
- Lead-time demand distribution from forecast uncertainty
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class CostParams:
    holding_cost_per_unit_day: float = 0.05   # $/unit/day
    order_fixed_cost: float = 75.0            # $ per order placed
    stockout_cost_per_unit: float = 5.0       # $/unit of unmet demand
    unit_cost: float = 10.0                   # purchase price per unit


@dataclass
class ReplenishmentPolicy:
    sku: str
    reorder_point: float        # s: trigger reorder when inventory <= s
    order_up_to: float          # S: order enough to reach S
    eoq: float                  # Economic Order Quantity
    safety_stock: float
    lead_time_days: int
    service_level: float        # target fill rate
    avg_daily_demand: float
    demand_std_daily: float
    annual_cost_estimate: float  # approximate total annual cost


def compute_eoq(annual_demand: float, order_cost: float, holding_cost_annual: float) -> float:
    """Wilson EOQ formula."""
    if annual_demand <= 0 or holding_cost_annual <= 0:
        return 1.0
    return np.sqrt(2 * annual_demand * order_cost / holding_cost_annual)


def compute_safety_stock(
    demand_std_daily: float,
    lead_time_days: int,
    service_level: float,
    lead_time_std: float = 0.0,
    avg_daily_demand: float = 0.0,
) -> float:
    """
    Safety stock accounting for demand variability and optional lead-time variability.

    SS = z * sqrt(L * sigma_d^2 + d_bar^2 * sigma_L^2)
    """
    z = stats.norm.ppf(service_level)
    variance = lead_time_days * demand_std_daily**2 + avg_daily_demand**2 * lead_time_std**2
    return z * np.sqrt(variance)


class InventoryOptimizer:
    """
    Computes optimal (s, S) reorder policies for each SKU given demand forecasts.
    """

    def __init__(
        self,
        cost_params: Optional[CostParams] = None,
        lead_time_days: int = 5,
        lead_time_std: float = 1.0,
        service_level: float = 0.95,
    ):
        self.costs = cost_params or CostParams()
        self.lead_time = lead_time_days
        self.lead_time_std = lead_time_std
        self.service_level = service_level

    def optimize(self, forecast_df: pd.DataFrame) -> dict[str, ReplenishmentPolicy]:
        """
        Derive (s, S) policies from forecast statistics.

        forecast_df must have columns: sku, forecast, forecast_std
        """
        policies: dict[str, ReplenishmentPolicy] = {}

        for sku, grp in forecast_df.groupby("sku"):
            avg_daily = grp["forecast"].mean()
            std_daily = grp["forecast"].std()

            if "forecast_std" in grp.columns:
                model_std = grp["forecast_std"].mean()
                combined_std = np.sqrt(std_daily**2 + model_std**2)
            else:
                combined_std = std_daily

            annual_demand = avg_daily * 365
            annual_holding = self.costs.holding_cost_per_unit_day * 365 * self.costs.unit_cost

            eoq = compute_eoq(annual_demand, self.costs.order_fixed_cost, annual_holding)
            ss = compute_safety_stock(
                combined_std,
                self.lead_time,
                self.service_level,
                self.lead_time_std,
                avg_daily,
            )

            lead_time_demand = avg_daily * self.lead_time
            reorder_point = lead_time_demand + ss
            order_up_to = reorder_point + eoq

            # Approximate annual cost: holding + ordering + expected stockout cost
            n_orders = annual_demand / max(eoq, 1)
            avg_inventory = ss + eoq / 2
            annual_holding_cost = avg_inventory * self.costs.holding_cost_per_unit_day * 365
            annual_order_cost = n_orders * self.costs.order_fixed_cost
            # Expected annual stockout cost (simplified: ~(1-service_level) * demand * cost)
            annual_stockout_cost = (1 - self.service_level) * annual_demand * self.costs.stockout_cost_per_unit
            total_cost = annual_holding_cost + annual_order_cost + annual_stockout_cost

            policies[str(sku)] = ReplenishmentPolicy(
                sku=str(sku),
                reorder_point=round(reorder_point, 1),
                order_up_to=round(order_up_to, 1),
                eoq=round(eoq, 1),
                safety_stock=round(ss, 1),
                lead_time_days=self.lead_time,
                service_level=self.service_level,
                avg_daily_demand=round(avg_daily, 2),
                demand_std_daily=round(combined_std, 2),
                annual_cost_estimate=round(total_cost, 2),
            )

        return policies

    def policies_to_dataframe(self, policies: dict[str, ReplenishmentPolicy]) -> pd.DataFrame:
        rows = [vars(p) for p in policies.values()]
        return pd.DataFrame(rows)
