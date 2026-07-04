"""
End-to-end retail replenishment pipeline.

Run:  python pipeline.py
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

warnings.filterwarnings("ignore")

from src.data_generator import generate_demand, add_lag_features
from src.demand_forecaster import DemandForecaster
from src.inventory_optimizer import InventoryOptimizer, CostParams
from src.supply_chain_simulator import SupplyChainSimulator
from src.ai_analyst import InventoryAnalyst

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def print_section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def main():
    # ------------------------------------------------------------------ #
    # 1. Generate synthetic demand data                                   #
    # ------------------------------------------------------------------ #
    print_section("1. Generating Synthetic Demand Data")
    raw_df = generate_demand(start="2023-01-01", periods=730, seed=42)
    print(f"  SKUs: {raw_df['sku'].nunique()}  |  Days: {raw_df['date'].nunique()}")
    print(f"  Total rows: {len(raw_df):,}")
    print(f"  Date range: {raw_df['date'].min().date()} -> {raw_df['date'].max().date()}")

    # Save raw demand
    raw_df.to_csv(f"{OUTPUT_DIR}/demand_raw.csv", index=False)

    # ------------------------------------------------------------------ #
    # 2. Feature engineering                                               #
    # ------------------------------------------------------------------ #
    print_section("2. Engineering Lag & Rolling Features")
    feat_df = add_lag_features(raw_df, lags=[1, 7, 14, 28])
    print(f"  Feature matrix shape: {feat_df.shape}")
    print(f"  Features: {[c for c in feat_df.columns if c not in ('date','sku','demand','is_promo')]}")

    # ------------------------------------------------------------------ #
    # 3. Train demand forecaster                                           #
    # ------------------------------------------------------------------ #
    print_section("3. Training Random Forest Demand Forecaster")
    forecaster = DemandForecaster(n_estimators=150, random_state=42)
    metrics = forecaster.fit(feat_df, test_fraction=0.20)

    print(f"\n  {'SKU':<10} {'MAE':>8} {'RMSE':>8} {'MAPE%':>8}")
    print(f"  {'-'*36}")
    for sku, m in metrics.items():
        print(f"  {sku:<10} {m['mae']:>8.1f} {m['rmse']:>8.1f} {m['mape_pct']:>7.1f}%")

    # Generate forecasts for all rows (used in optimizer)
    forecast_df = forecaster.predict(feat_df)
    forecast_df.to_csv(f"{OUTPUT_DIR}/demand_forecast.csv", index=False)

    # Feature importance
    fi = forecaster.feature_importance()
    print(f"\n  Top 5 features by importance:")
    for _, row in fi.head(5).iterrows():
        print(f"    {row['feature']:<25} {row['importance']:.4f}")

    # ------------------------------------------------------------------ #
    # 4. Inventory optimization                                            #
    # ------------------------------------------------------------------ #
    print_section("4. Computing Optimal (s, S) Replenishment Policies")
    cost_params = CostParams(
        holding_cost_per_unit_day=0.04,
        order_fixed_cost=80.0,
        stockout_cost_per_unit=6.0,
        unit_cost=12.0,
    )
    optimizer = InventoryOptimizer(
        cost_params=cost_params,
        lead_time_days=5,
        lead_time_std=1.0,
        service_level=0.95,
    )
    policies = optimizer.optimize(forecast_df)
    policy_df = optimizer.policies_to_dataframe(policies)
    policy_df.to_csv(f"{OUTPUT_DIR}/replenishment_policies.csv", index=False)

    print(f"\n  {'SKU':<10} {'ROP':>8} {'S':>8} {'EOQ':>8} {'Safety':>8} {'Avg Daily':>10}")
    print(f"  {'-'*56}")
    for sku, p in policies.items():
        print(f"  {sku:<10} {p.reorder_point:>8.0f} {p.order_up_to:>8.0f} "
              f"{p.eoq:>8.0f} {p.safety_stock:>8.0f} {p.avg_daily_demand:>10.1f}")

    # ------------------------------------------------------------------ #
    # 5. Supply chain simulation                                           #
    # ------------------------------------------------------------------ #
    print_section("5. Running Supply Chain Simulation (180-day horizon)")
    simulator = SupplyChainSimulator(cost_params=cost_params)
    sim_results = simulator.run(raw_df, policies, sim_days=180, seed=99)
    sim_results.to_csv(f"{OUTPUT_DIR}/simulation_results.csv", index=False)

    # Summary comparison
    comparison = (
        sim_results.groupby("policy_type")[["fill_rate", "service_level", "total_cost", "avg_inventory"]]
        .mean()
        .round(4)
    )
    print(f"\n  Aggregate comparison (mean across all SKUs):")
    print(comparison.to_string())

    opt = sim_results[sim_results["policy_type"] == "optimized"]["total_cost"].sum()
    naive = sim_results[sim_results["policy_type"] == "naive"]["total_cost"].sum()
    savings_pct = (naive - opt) / naive * 100
    print(f"\n  Total cost savings (optimized vs. naive): {savings_pct:.1f}%")

    # ------------------------------------------------------------------ #
    # 6. AI-generated analysis                                             #
    # ------------------------------------------------------------------ #
    print_section("6. Running AI Inventory Analyst")
    analyst = InventoryAnalyst()
    report = analyst.analyze(policy_df, sim_results, metrics, cost_params)
    report_path = f"{OUTPUT_DIR}/analyst_report.txt"
    with open(report_path, "w") as f:
        f.write(report.to_text())
    print(report.to_text())
    print(f"\n  Report saved to {report_path}")

    # ------------------------------------------------------------------ #
    # 7. Visualizations                                                    #
    # ------------------------------------------------------------------ #
    print_section("7. Generating Visualizations")
    _plot_demand_and_forecast(raw_df, forecast_df)
    _plot_policy_summary(policy_df)
    _plot_simulation_comparison(sim_results)
    print(f"  Saved charts to {OUTPUT_DIR}/")

    print_section("Pipeline Complete")
    print(f"  All outputs written to '{OUTPUT_DIR}/'")


def _plot_demand_and_forecast(raw_df: pd.DataFrame, forecast_df: pd.DataFrame):
    skus = sorted(raw_df["sku"].unique())
    fig, axes = plt.subplots(len(skus), 1, figsize=(14, 3.5 * len(skus)), sharex=False)
    fig.suptitle("Actual vs. Forecast Demand by SKU", fontsize=14, fontweight="bold")

    for ax, sku in zip(axes, skus):
        act = raw_df[raw_df["sku"] == sku].sort_values("date")
        fc = forecast_df[forecast_df["sku"] == sku].sort_values("date")

        # Only plot last 120 days for clarity
        act_tail = act.tail(120)
        fc_tail = fc.tail(120)

        ax.plot(act_tail["date"], act_tail["demand"], color="#2c7bb6", alpha=0.7, lw=1.2, label="Actual")
        ax.plot(fc_tail["date"], fc_tail["forecast"], color="#d7191c", lw=1.5, label="Forecast", ls="--")
        if "forecast_low" in fc_tail.columns:
            ax.fill_between(
                fc_tail["date"],
                fc_tail["forecast_low"],
                fc_tail["forecast_high"],
                alpha=0.15, color="#d7191c", label="90% PI",
            )
        ax.set_title(sku, fontsize=11)
        ax.set_ylabel("Units")
        ax.legend(fontsize=8, loc="upper left")
        ax.tick_params(axis="x", labelsize=8)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/demand_forecast.png", dpi=120, bbox_inches="tight")
    plt.close()


def _plot_policy_summary(policy_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Replenishment Policy Parameters by SKU", fontsize=13, fontweight="bold")

    x = range(len(policy_df))
    labels = policy_df["sku"].tolist()
    colors = ["#4575b4", "#91bfdb", "#fee090", "#fc8d59", "#d73027"]

    axes[0].bar(x, policy_df["reorder_point"], color=colors)
    axes[0].bar(x, policy_df["safety_stock"], color="#2ca02c", alpha=0.6, label="Safety Stock")
    axes[0].set_title("Reorder Point (s) & Safety Stock")
    axes[0].set_xticks(list(x)); axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Units"); axes[0].legend()

    axes[1].bar(x, policy_df["eoq"], color=colors)
    axes[1].set_title("Economic Order Quantity (EOQ)")
    axes[1].set_xticks(list(x)); axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Units")

    axes[2].bar(x, policy_df["annual_cost_estimate"] / 1000, color=colors)
    axes[2].set_title("Est. Annual Total Cost ($K)")
    axes[2].set_xticks(list(x)); axes[2].set_xticklabels(labels)
    axes[2].set_ylabel("$K")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/policy_summary.png", dpi=120, bbox_inches="tight")
    plt.close()


def _plot_simulation_comparison(sim_results: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Optimized (s,S) vs. Naive Policy Simulation Results", fontsize=13, fontweight="bold")

    metrics = [
        ("fill_rate", "Fill Rate", axes[0, 0]),
        ("service_level", "Service Level (No-Stockout Days)", axes[0, 1]),
        ("total_cost", "Total Cost ($)", axes[1, 0]),
        ("avg_inventory", "Avg Inventory (Units)", axes[1, 1]),
    ]

    skus = sim_results["sku"].unique()
    x = np.arange(len(skus))
    width = 0.35

    for metric, title, ax in metrics:
        opt_vals = [sim_results[(sim_results["sku"] == s) & (sim_results["policy_type"] == "optimized")][metric].values[0] for s in skus]
        naive_vals = [sim_results[(sim_results["sku"] == s) & (sim_results["policy_type"] == "naive")][metric].values[0] for s in skus]

        bars1 = ax.bar(x - width/2, opt_vals, width, label="Optimized (s,S)", color="#2166ac", alpha=0.85)
        bars2 = ax.bar(x + width/2, naive_vals, width, label="Naive Baseline", color="#d6604d", alpha=0.85)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(x); ax.set_xticklabels(skus, fontsize=9)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/simulation_comparison.png", dpi=120, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
