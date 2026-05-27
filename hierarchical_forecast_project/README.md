# Hierarchical Retail Demand Forecasting with MinT Reconciliation

## Overview

End-to-end hierarchical time series forecasting system built on the Instacart
Online Grocery Shopping Dataset 2017. The project forecasts weekly product
demand across a 3-level hierarchy (department > aisle > product), implements
Minimum Trace (MinT) reconciliation to produce coherent forecasts at all levels,
and adds a safety stock recommendation layer for inventory planning.

---

## Dataset

**Source:** Instacart Online Grocery Shopping Dataset 2017
**Download:** https://www.instacart.com/datasets/grocery-shopping-2017
**License:** Non-commercial use

| File | Rows | Description |
|---|---|---|
| orders.csv | 3.4M | Order metadata per user |
| order_products__prior.csv | 32.4M | Product-order associations |
| products.csv | 49,688 | Product names and hierarchy IDs |
| aisles.csv | 134 | Aisle labels |
| departments.csv | 21 | Department labels |

Place all files in `data/instacart_data/` before running the notebook.

---

## Hierarchy Structure
---

## Methodology

### 1. Pseudo-timeline construction
The Instacart dataset contains no absolute dates. A pseudo-timeline is
reconstructed by cumulative sum of `days_since_prior_order` per user,
then resampled to weekly demand counts per product.

### 2. Product filtering
Products active in fewer than the top 5,000 by week coverage are dropped,
retaining high-signal series and keeping the S matrix tractable in memory.

### 3. Base forecasting
Three independent LightGBM models are trained:

| Level | Series | Training rows | Features |
|---|---|---|---|
| Leaf (product) | 5,000 | 190,000 | lag_1/2/4/8, roll_mean_4, week, dept_id, aisle_id |
| Aisle | 130 | 4,940 | lag_1/2/4/8, roll_mean_4, week |
| Dept | 21 | 798 | lag_1/2/4/8, roll_mean_4, week |

All models use `regression_l1` (MAE) objective with Tweedie-appropriate
settings for zero-inflated demand distributions.

### 4. MinT reconciliation
The three independent models produce incoherent forecasts -- leaf-level
forecasts summed to total differed from dept-level forecasts by ~3,800 units
per week on average. MinT reconciliation finds the minimum-variance coherent
revision using the WLS-var estimator:
Where W is a diagonal matrix of per-series forecast error variances
(Ledoit-Wolf shrinkage approximation). The system is solved via Cholesky
decomposition of the 5,000 x 5,000 normal equations matrix (~100MB).

### 5. Safety stock layer
Reorder recommendations are generated per product using:
Where σ_demand is estimated from in-sample residual standard deviation
per product and lead_time = 1 week.

---

## Results

### Forecast accuracy (MAE, weeks 46-52)

| Method | Leaf | Aisle | Dept | Total |
|---|---|---|---|---|
| Bottom-up | 7.42 | 228.6 | 1,400.7 | 29,353 |
| Top-down | 9.45 | 254.2 | 1,508.2 | 29,353 |
| MinT | 7.46 | 231.7 | 1,421.0 | 29,763 |

Bottom-up performs best in this dataset because the leaf-level LightGBM model
(190k training rows, rich lag features) dominates the aggregate models trained
on sparse series (798-4,940 rows). This validates MinT theory: reconciliation
provides the largest gains when aggregate models carry independent signal not
captured at the leaf level.

**Coherence:** MinT reconciled forecasts sum exactly across all hierarchy
levels (max discrepancy = 0.00000000).

### SHAP feature importance (leaf model)

| Feature | Mean |SHAP| | Interpretation |
|---|---|---|
| roll_mean_4 | 38.54 | 4-week demand baseline dominates |
| lag_1 | 20.30 | Last week is strong short-term signal |
| lag_8 | 12.14 | 2-month cycle present |
| lag_4 | 12.03 | Monthly cycle present |
| lag_2 | 10.65 | Bi-weekly pattern |
| week | 1.64 | Weak time trend |
| aisle_id | 0.41 | Category adds minimal signal |
| department_id | 0.21 | Category adds minimal signal |

**Key insight:** Once demand history is conditioned on, product category
adds almost no predictive signal. Demand history dominates category membership.

### Safety stock recommendations (week 46, 95% service level)

| Product | Forecast | Demand Std | Safety Stock | Reorder Point |
|---|---|---|---|---|
| Banana | 3,538 | 2,368 | 3,896 | 7,434 |
| Bag of Organic Bananas | 3,403 | 1,164 | 1,915 | 5,318 |
| Organic Strawberries | 2,287 | 884 | 1,454 | 3,741 |
| Organic Baby Spinach | 2,154 | 575 | 946 | 3,100 |
| Organic Hass Avocado | 1,776 | 842 | 1,386 | 3,162 |

Full recommendations for all 5,000 products in `results/inventory_recommendations.csv`.

---

## Incoherence Analysis

Before reconciliation, independent models produced conflicting demand signals:

| Comparison | Weekly gap |
|---|---|
| Leaf vs Dept summed to total | 3,843 units |
| Leaf vs Aisle summed to total | 4,711 units |

MinT resolves this by finding the optimal weighted average revision that
minimizes total forecast error variance across all 5,152 series simultaneously.

---

## Limitations

1. **No absolute dates:** The Instacart dataset anonymizes order dates.
   The pseudo-timeline assumes consistent inter-order intervals, which may
   not reflect real calendar seasonality (holidays, promotions).

2. **End-of-dataset effect:** Weeks 51-52 show a sharp demand collapse
   caused by data truncation (users with no further recorded orders appear
   as zero demand). This artificially inflates MAE in the test period and
   makes safety stock costs appear higher than in a production setting.

3. **Aggregate model data sparsity:** Dept and aisle models are trained on
   21 and 130 series respectively. Richer aggregate models (e.g. adding
   user-level features or external signals) would increase the benefit of
   MinT reconciliation.

---

## Repository Structure
---

## Environment Setup

```bash
conda create -n instacart_env python=3.10 -y
conda activate instacart_env
pip install pandas polars numpy scipy scikit-learn lightgbm \
    statsforecast hierarchicalforecast matplotlib seaborn \
    shap ipykernel jupyter
```

---

## Key Libraries

| Library | Version | Purpose |
|---|---|---|
| lightgbm | 4.x | Base forecasting at all hierarchy levels |
| scipy | 1.x | Sparse S matrix, Cholesky solver |
| shap | 0.x | Feature importance explanation |
| pandas | 2.x | Data manipulation |
| matplotlib | 3.x | Visualization |

---

## Citation

"The Instacart Online Grocery Shopping Dataset 2017", Accessed from
https://www.instacart.com/datasets/grocery-shopping-2017

---

## Author

Deveshree Mohile
M.S. Data Science, Arizona State University
github.com/devmohile
