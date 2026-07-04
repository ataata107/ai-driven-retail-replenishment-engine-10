"""
LLM-powered supply chain inventory analyst.

Uses Claude (claude-sonnet-4-6) when ANTHROPIC_API_KEY is set; falls back to a
rule-based template engine that produces identically structured output so the
project runs without any external credentials.
"""

from __future__ import annotations

import json
import os
import textwrap
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class AnalysisReport:
    executive_summary: str
    sku_insights: dict[str, str]
    risk_flags: list[str]
    action_items: list[str]
    mode: str  # "llm" or "rule_based"

    def to_text(self) -> str:
        lines = ["=" * 60, "  AI-Generated Inventory Analysis Report", "=" * 60]
        lines += ["", "EXECUTIVE SUMMARY", "-" * 40, self.executive_summary]
        lines += ["", "PER-SKU INSIGHTS", "-" * 40]
        for sku, insight in self.sku_insights.items():
            lines += [f"\n[{sku}]", textwrap.fill(insight, width=72)]
        if self.risk_flags:
            lines += ["", "RISK FLAGS", "-" * 40]
            lines += [f"  • {r}" for r in self.risk_flags]
        if self.action_items:
            lines += ["", "RECOMMENDED ACTIONS", "-" * 40]
            for i, action in enumerate(self.action_items, 1):
                lines += [f"  {i}. {action}"]
        lines += ["", f"  [Analysis mode: {self.mode}]"]
        return "\n".join(lines)


def _build_context_dict(
    policy_df: pd.DataFrame,
    sim_results: pd.DataFrame,
    forecast_metrics: dict[str, dict],
    cost_params: object,
) -> dict:
    """Assemble numeric pipeline outputs into a dict for LLM or rule-based analysis."""
    skus = policy_df["sku"].tolist()
    opt = sim_results[sim_results["policy_type"] == "optimized"]
    naive = sim_results[sim_results["policy_type"] == "naive"]

    total_opt_cost = opt["total_cost"].sum()
    total_naive_cost = naive["total_cost"].sum()
    savings_pct = (total_naive_cost - total_opt_cost) / max(total_naive_cost, 1) * 100

    sku_data = {}
    for _, row in policy_df.iterrows():
        sku = row["sku"]
        opt_row = opt[opt["sku"] == sku].iloc[0] if len(opt[opt["sku"] == sku]) else {}
        cv = row["demand_std_daily"] / max(row["avg_daily_demand"], 1)
        ss_ratio = row["safety_stock"] / max(row["reorder_point"], 1)
        orders_per_year = row["avg_daily_demand"] * 365 / max(row["eoq"], 1)
        sku_data[sku] = {
            "avg_daily_demand": round(float(row["avg_daily_demand"]), 1),
            "demand_std_daily": round(float(row["demand_std_daily"]), 1),
            "cv": round(cv, 3),
            "eoq": round(float(row["eoq"]), 0),
            "safety_stock": round(float(row["safety_stock"]), 0),
            "reorder_point": round(float(row["reorder_point"]), 0),
            "order_up_to": round(float(row["order_up_to"]), 0),
            "ss_ratio": round(ss_ratio, 3),
            "orders_per_year": round(orders_per_year, 1),
            "annual_cost_est": round(float(row["annual_cost_estimate"]), 0),
            "fill_rate": round(float(opt_row.get("fill_rate", 0)), 4) if isinstance(opt_row, pd.Series) else 0,
            "service_level": round(float(opt_row.get("service_level", 0)), 4) if isinstance(opt_row, pd.Series) else 0,
            "avg_inventory": round(float(opt_row.get("avg_inventory", 0)), 1) if isinstance(opt_row, pd.Series) else 0,
            "mape_pct": forecast_metrics.get(sku, {}).get("mape_pct", None),
        }

    return {
        "skus": skus,
        "sku_data": sku_data,
        "portfolio_savings_pct": round(savings_pct, 1),
        "total_optimized_cost": round(total_opt_cost, 0),
        "total_naive_cost": round(total_naive_cost, 0),
        "n_skus": len(skus),
    }


class InventoryAnalyst:
    """
    Generates natural-language supply chain insights from pipeline outputs.

    Usage:
        analyst = InventoryAnalyst()
        report = analyst.analyze(policy_df, sim_results, forecast_metrics, cost_params)
        print(report.to_text())

    Set ANTHROPIC_API_KEY in the environment to enable LLM-backed analysis.
    Otherwise, a rule-based engine produces equivalent structured output.
    """

    def __init__(self, model: str = "claude-sonnet-4-6"):
        self.model = model
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        self._use_llm = bool(api_key)
        if self._use_llm:
            try:
                import anthropic  # noqa: F401 — presence check only at init
                self._anthropic = anthropic
            except ImportError:
                self._use_llm = False

    def analyze(
        self,
        policy_df: pd.DataFrame,
        sim_results: pd.DataFrame,
        forecast_metrics: dict[str, dict],
        cost_params: object,
    ) -> AnalysisReport:
        ctx = _build_context_dict(policy_df, sim_results, forecast_metrics, cost_params)
        if self._use_llm:
            return self._analyze_with_llm(ctx)
        return self._analyze_rule_based(ctx)

    # ------------------------------------------------------------------ #
    # LLM path                                                             #
    # ------------------------------------------------------------------ #

    def _build_prompt(self, ctx: dict) -> str:
        return textwrap.dedent(f"""
        You are an expert supply chain analyst. Below are the outputs from an
        AI-driven inventory optimization pipeline covering {ctx['n_skus']} retail SKUs.
        Analyze these results and return a JSON object with exactly these keys:
          executive_summary (string, 3–4 sentences)
          sku_insights (object: SKU → 2-sentence insight string)
          risk_flags (array of strings, each a concrete risk)
          action_items (array of strings, each a prioritized recommendation)

        Return ONLY valid JSON, no prose around it.

        Pipeline outputs:
        {json.dumps(ctx, indent=2)}
        """).strip()

    def _analyze_with_llm(self, ctx: dict) -> AnalysisReport:
        client = self._anthropic.Anthropic()
        message = client.messages.create(
            model=self.model,
            max_tokens=1024,
            messages=[{"role": "user", "content": self._build_prompt(ctx)}],
        )
        raw = message.content[0].text.strip()
        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = "\n".join(raw.split("\n")[1:])
            raw = raw.rstrip("`").strip()
        parsed = json.loads(raw)
        return AnalysisReport(
            executive_summary=parsed["executive_summary"],
            sku_insights=parsed["sku_insights"],
            risk_flags=parsed.get("risk_flags", []),
            action_items=parsed.get("action_items", []),
            mode="llm",
        )

    # ------------------------------------------------------------------ #
    # Rule-based fallback                                                  #
    # ------------------------------------------------------------------ #

    def _analyze_rule_based(self, ctx: dict) -> AnalysisReport:
        sku_data = ctx["sku_data"]
        skus = ctx["skus"]

        # ---------- portfolio-level stats ----------
        avg_cv = np.mean([d["cv"] for d in sku_data.values()])
        avg_fill = np.mean([d["fill_rate"] for d in sku_data.values()])
        high_cv_skus = [s for s, d in sku_data.items() if d["cv"] > avg_cv * 1.3]
        low_fill_skus = [s for s, d in sku_data.items() if d["fill_rate"] < 0.999]
        high_cost_sku = max(sku_data, key=lambda s: sku_data[s]["annual_cost_est"])
        high_freq_skus = [s for s, d in sku_data.items() if d["orders_per_year"] > 30]
        poor_forecast_skus = [
            s for s, d in sku_data.items()
            if d["mape_pct"] is not None and d["mape_pct"] > 15
        ]

        savings = ctx["portfolio_savings_pct"]

        # ---------- executive summary ----------
        summary = (
            f"The optimized (s, S) replenishment policies deliver a {savings:.1f}% cost "
            f"reduction versus the naive baseline across all {ctx['n_skus']} SKUs, "
            f"while sustaining a portfolio mean fill rate of {avg_fill*100:.2f}%. "
            f"Demand variability (mean CV {avg_cv:.2f}) is the primary driver of safety-stock "
            f"sizing, with {'high-CV SKUs (' + ', '.join(high_cv_skus) + ') requiring disproportionately large buffers' if high_cv_skus else 'relatively uniform demand patterns across the portfolio'}. "
            f"{'Forecast accuracy is strong (MAPE < 15%) for all SKUs, supporting tight safety-stock calibration.' if not poor_forecast_skus else 'Forecast accuracy should be improved for ' + ', '.join(poor_forecast_skus) + ' before tightening safety-stock parameters.'}"
        )

        # ---------- per-SKU insights ----------
        sku_insights: dict[str, str] = {}
        for sku, d in sku_data.items():
            vol_label = "high" if d["cv"] > 0.5 else ("moderate" if d["cv"] > 0.25 else "low")
            ss_pct = d["ss_ratio"] * 100
            mape_note = (
                f" Forecast MAPE of {d['mape_pct']:.1f}% {'exceeds the 15% threshold — consider additional features or a more expressive model' if d['mape_pct'] > 15 else 'is within acceptable bounds'}."
                if d["mape_pct"] is not None else ""
            )
            sku_insights[sku] = (
                f"{sku} has {vol_label} demand volatility (CV {d['cv']:.2f}), "
                f"driving a safety stock equal to {ss_pct:.0f}% of the reorder point; "
                f"at {d['orders_per_year']:.0f} replenishment orders per year the EOQ of "
                f"{d['eoq']:.0f} units balances ordering and holding costs."
                f"{mape_note}"
            )

        # ---------- risk flags ----------
        risks: list[str] = []
        if high_cv_skus:
            risks.append(
                f"Elevated demand volatility for {', '.join(high_cv_skus)} (CV > {avg_cv*1.3:.2f}): "
                f"safety stock buffers may be insufficient during multi-sigma demand events."
            )
        if low_fill_skus:
            risks.append(
                f"Simulated fill rate fell below 99.9% for {', '.join(low_fill_skus)}: "
                f"consider raising the service-level target or increasing safety-stock multiplier."
            )
        if high_freq_skus:
            risks.append(
                f"High order frequency (> 30 orders/year) for {', '.join(high_freq_skus)} "
                f"could strain supplier relationships; evaluate supplier consolidation or larger batch sizes."
            )
        if poor_forecast_skus:
            risks.append(
                f"Forecast MAPE exceeds 15% for {', '.join(poor_forecast_skus)}: "
                f"inflated safety-stock estimates may result in excess carrying costs."
            )
        if not risks:
            risks.append("No critical risks identified; all SKUs are within acceptable operational bounds.")

        # ---------- action items ----------
        actions: list[str] = []
        actions.append(
            f"Transition all SKUs from the naive 2-week cycle policy to the computed (s, S) "
            f"parameters; estimated annual savings: "
            f"${(ctx['total_naive_cost'] - ctx['total_optimized_cost']) * (365/180):,.0f}."
        )
        if high_cv_skus:
            actions.append(
                f"Run a monthly policy recalibration for {', '.join(high_cv_skus)} "
                f"using the most recent 90-day demand window to track demand-pattern shifts."
            )
        actions.append(
            f"Prioritize forecast improvement for {high_cost_sku} (highest annual cost estimate "
            f"at ${sku_data[high_cost_sku]['annual_cost_est']:,.0f}): "
            f"a 10% MAPE reduction there yields the largest safety-stock savings."
        )
        actions.append(
            "Integrate real supplier lead-time variability data to replace the synthetic "
            "σ_L assumption; even small reductions in lead-time uncertainty compound into "
            "meaningful safety-stock reductions across the SKU portfolio."
        )

        return AnalysisReport(
            executive_summary=summary,
            sku_insights=sku_insights,
            risk_flags=risks,
            action_items=actions,
            mode="rule_based",
        )
