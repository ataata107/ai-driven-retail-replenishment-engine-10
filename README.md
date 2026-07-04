# AI-Driven Retail Replenishment Engine

An end-to-end system that combines **ML demand forecasting**, **operations-research inventory optimization**, and **discrete-event supply chain simulation** to automatically compute and validate optimal replenishment policies for multi-SKU retail environments.

---

## Technical Overview

The pipeline executes four stages:

```
Synthetic Demand Data
        │
        ▼
Feature Engineering (lags, rolling stats, calendar features)
        │
        ▼
Random Forest Demand Forecaster  ──►  Point forecasts + prediction intervals
        │
        ▼
(s, S) Inventory Optimizer  ──►  EOQ · Safety Stock · Reorder Point · Order-Up-To
        │
        ▼
Discrete-Event Supply Chain Simulation  ──►  Fill rate · Cost · Service level
```

### 1. Demand Generation

Realistic synthetic demand is produced for five SKUs using a multiplicative model:

```
demand(t) = base × trend(t) × seasonal_weekly(t) × seasonal_annual(t) × promo(t) + ε
```

- **Weekly seasonality**: day-of-week multiplier calibrated to a typical retail footfall curve
- **Annual seasonality**: sinusoidal component peaking in Q4
- **Promotional spikes**: stochastic lift events (2–6% of days)
- **Noise**: Gaussian noise scaled to 12% of the mean

### 2. ML Demand Forecasting

A **Random Forest** model is trained per SKU with engineered features:

| Feature class | Examples |
|---|---|
| Calendar | day_of_week, month, day_of_year, week_of_year |
| Promotional | is_promo flag |
| Lag features | lag_1, lag_7, lag_14, lag_28 |
| Rolling stats | 7 / 14 / 28-day rolling mean and std |

Prediction intervals are computed from the variance across individual decision trees — no separate quantile model needed.

Typical out-of-sample accuracy: **MAPE 10–15%** per SKU.

### 3. Inventory Optimization

Optimal (s, S) parameters are derived analytically from forecast statistics:

**Economic Order Quantity (EOQ):**
```
EOQ = sqrt(2 × D × K / h)
```
where D = annual demand, K = fixed order cost, h = annual holding cost per unit.

**Safety Stock:**
```
SS = z × sqrt(L × σ_d² + d̄² × σ_L²)
```
where z = service-level z-score, L = lead time, σ_d = demand std, σ_L = lead-time std.

**Reorder Point:**  `s = d̄ × L + SS`  
**Order-Up-To Level:**  `S = s + EOQ`

### 4. Supply Chain Simulation

A day-by-day discrete-event simulation validates the derived policy against a **naive baseline** (fixed 2-week order cycle, double the mean lead-time demand as reorder trigger):

- Orders travel through a configurable lead-time pipeline
- Demand is realized daily; unmet demand is recorded as lost sales
- Metrics tracked: fill rate, service level (no-stockout day fraction), holding cost, order cost, stockout cost

Typical result: the optimized (s, S) policy achieves **15–20% lower total cost** while maintaining a ≥ 99.9% fill rate, compared to the naive baseline.

---

## Project Structure

```
.
├── pipeline.py                   # End-to-end runner
├── requirements.txt
├── src/
│   ├── data_generator.py         # Synthetic demand with seasonality & promos
│   ├── demand_forecaster.py      # Random Forest per-SKU forecaster
│   ├── inventory_optimizer.py    # EOQ + safety stock + (s,S) policy
│   └── supply_chain_simulator.py # Discrete-event inventory simulation
├── tests/
│   └── test_pipeline.py          # 17 unit & integration tests
└── outputs/                      # Generated after running the pipeline
    ├── demand_raw.csv
    ├── demand_forecast.csv
    ├── demand_forecast.png
    ├── replenishment_policies.csv
    ├── policy_summary.png
    └── simulation_comparison.png
```

---

## Quick Start

```bash
pip install -r requirements.txt
python pipeline.py
```

Run tests:

```bash
pytest tests/ -v
```

---

## Sample Output

After running the pipeline:

| SKU | Avg Daily Demand | Reorder Point (s) | Order-Up-To (S) | EOQ | Safety Stock |
|-----|---:|---:|---:|---:|---:|
| SKU_A | 127.9 | 892 | 1099 | 206 | 253 |
| SKU_B | 59.5 | 411 | 552 | 141 | 114 |
| SKU_C | 214.3 | 1534 | 1801 | 267 | 463 |
| SKU_D | 34.9 | 234 | 342 | 108 | 60 |
| SKU_E | 86.0 | 598 | 767 | 169 | 168 |

Simulation comparison (180-day horizon, mean across SKUs):

| Policy | Fill Rate | Service Level | Total Cost |
|---|---:|---:|---:|
| Optimized (s, S) | 99.94% | 99.67% | $8,404 |
| Naive Baseline | 100.00% | 100.00% | $10,209 |

> The naive baseline achieves perfect fill rate by holding excess inventory (avg 1,285 units vs. 338 for the optimized policy), resulting in 17.7% higher total cost due to over-stocking.

---

## Configuration

Key parameters can be tuned in `pipeline.py`:

```python
CostParams(
    holding_cost_per_unit_day=0.04,   # $/unit/day carrying cost
    order_fixed_cost=80.0,            # $ per purchase order
    stockout_cost_per_unit=6.0,       # $ per unit of lost sales
    unit_cost=12.0,                   # purchase price per unit
)

InventoryOptimizer(
    lead_time_days=5,         # supplier lead time
    lead_time_std=1.0,        # lead-time variability (days)
    service_level=0.95,       # target fill rate for safety stock sizing
)
```

---

## Key Design Decisions

- **Per-SKU models** rather than a single global model to capture heterogeneous demand patterns across product categories.
- **Tree ensemble variance** for prediction intervals avoids training a separate quantile model while providing calibrated uncertainty estimates.
- **Analytical (s, S) solution** rather than simulation-based optimization keeps policy computation fast and interpretable; the simulation is reserved for validation.
- **Lost-sales** rather than backlogging better matches retail reality where customers substitute or leave.
