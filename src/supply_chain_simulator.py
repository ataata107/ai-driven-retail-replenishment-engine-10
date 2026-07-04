"""
Discrete-event supply chain simulation.

Simulates daily inventory management under an (s, S) replenishment policy.
Tracks orders in transit, inventory levels, stockouts, and service metrics.
Supports two modes:
  - "naive": fixed reorder quantity regardless of demand forecast
  - "optimized": (s, S) policy derived from ML demand forecasts
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from src.inventory_optimizer import ReplenishmentPolicy, CostParams


@dataclass
class SimulationResult:
    sku: str
    policy_type: str
    days_simulated: int
    total_demand: int
    total_units_sold: int
    total_stockout_units: int
    fill_rate: float            # units_sold / total_demand
    service_level: float        # fraction of days with no stockout
    avg_inventory: float
    num_orders: int
    total_holding_cost: float
    total_order_cost: float
    total_stockout_cost: float
    total_cost: float


def simulate_sku(
    demand_series: np.ndarray,
    policy: ReplenishmentPolicy,
    initial_inventory: float | None = None,
    cost_params: CostParams | None = None,
    policy_type: str = "optimized",
    seed: int = 0,
) -> SimulationResult:
    """
    Simulate one SKU for len(demand_series) days under the given (s, S) policy.

    Orders arrive after lead_time_days. Demand is backlogged as lost sales.
    """
    rng = np.random.default_rng(seed)
    cp = cost_params or CostParams()
    n = len(demand_series)
    lead_time = policy.lead_time_days

    inventory = float(initial_inventory if initial_inventory is not None else policy.order_up_to)
    in_transit: list[tuple[int, float]] = []  # (arrival_day, qty)

    total_demand = 0
    total_sold = 0
    total_stockout = 0
    stockout_free_days = 0
    inv_sum = 0.0
    holding_cost = 0.0
    order_cost = 0.0
    stockout_cost = 0.0
    num_orders = 0

    for day in range(n):
        # Receive orders arriving today
        arrived = [(arr, qty) for arr, qty in in_transit if arr == day]
        for _, qty in arrived:
            inventory += qty
        in_transit = [(arr, qty) for arr, qty in in_transit if arr != day]

        # Realize demand
        d = int(demand_series[day])
        total_demand += d
        sold = min(d, int(inventory))
        lost = d - sold
        inventory = max(0.0, inventory - d)

        total_sold += sold
        total_stockout += lost

        if lost == 0:
            stockout_free_days += 1

        # Daily costs
        holding_cost += inventory * cp.holding_cost_per_unit_day
        stockout_cost += lost * cp.stockout_cost_per_unit
        inv_sum += inventory

        # Replenishment decision: place order if inventory position <= reorder_point
        on_order = sum(qty for _, qty in in_transit)
        inventory_position = inventory + on_order

        if inventory_position <= policy.reorder_point:
            order_qty = policy.order_up_to - inventory_position
            if order_qty > 0:
                arrival_day = day + lead_time
                in_transit.append((arrival_day, order_qty))
                order_cost += cp.order_fixed_cost
                num_orders += 1

    fill_rate = total_sold / max(total_demand, 1)
    service_level = stockout_free_days / n

    return SimulationResult(
        sku=policy.sku,
        policy_type=policy_type,
        days_simulated=n,
        total_demand=total_demand,
        total_units_sold=total_sold,
        total_stockout_units=total_stockout,
        fill_rate=round(fill_rate, 4),
        service_level=round(service_level, 4),
        avg_inventory=round(inv_sum / n, 2),
        num_orders=num_orders,
        total_holding_cost=round(holding_cost, 2),
        total_order_cost=round(order_cost, 2),
        total_stockout_cost=round(stockout_cost, 2),
        total_cost=round(holding_cost + order_cost + stockout_cost, 2),
    )


def build_naive_policy(demand_series: np.ndarray, policy: ReplenishmentPolicy) -> ReplenishmentPolicy:
    """
    Construct a naive fixed-order policy as a baseline:
    - reorder_point = 2 * avg_daily * lead_time (double the mean lead-time demand)
    - order qty = avg_daily * 14 (fixed 2-week supply)
    """
    from copy import deepcopy
    avg = demand_series.mean()
    naive = deepcopy(policy)
    naive.reorder_point = avg * policy.lead_time_days * 2
    naive.eoq = avg * 14
    naive.order_up_to = naive.reorder_point + naive.eoq
    naive.safety_stock = avg * policy.lead_time_days  # crude estimate
    return naive


class SupplyChainSimulator:
    """Runs simulations for all SKUs and compares optimized vs. naive policies."""

    def __init__(self, cost_params: CostParams | None = None):
        self.cost_params = cost_params or CostParams()

    def run(
        self,
        demand_df: pd.DataFrame,
        policies: dict[str, ReplenishmentPolicy],
        sim_days: int = 180,
        seed: int = 42,
    ) -> pd.DataFrame:
        """
        Simulate each SKU under both optimized and naive policies.

        demand_df: historical demand (uses last sim_days rows per SKU for validation).
        Returns a DataFrame with comparative results.
        """
        results = []
        for sku, policy in policies.items():
            sku_demand = demand_df[demand_df["sku"] == sku].sort_values("date")
            demand_series = sku_demand["demand"].values[-sim_days:]

            # Optimized policy
            opt_result = simulate_sku(
                demand_series, policy, cost_params=self.cost_params,
                policy_type="optimized", seed=seed,
            )
            results.append(vars(opt_result))

            # Naive baseline
            naive_policy = build_naive_policy(demand_series, policy)
            naive_result = simulate_sku(
                demand_series, naive_policy, cost_params=self.cost_params,
                policy_type="naive", seed=seed,
            )
            results.append(vars(naive_result))

        return pd.DataFrame(results)
