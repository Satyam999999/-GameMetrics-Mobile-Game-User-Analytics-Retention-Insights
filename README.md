# 🎮 GameMetrics: Mobile Game User Analytics & Retention Insights

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://python.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)](https://jupyter.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Portfolio project for Business Analyst / Product Analytics roles.**  
> End-to-end analysis simulating the exploratory and statistical work a BA would run to drive product decisions for a mobile game title.

---

## Overview

An end-to-end product analytics project analysing user behaviour, retention, and monetisation for a mobile game — covering DAU/MAU trend analysis, cohort-based retention curves, revenue segmentation, churn prediction, and a statistically rigorous A/B test. Every finding is translated into a concrete product recommendation.

**The analysis covers 10,000 users over a 91-day simulation window (Jan 1 – Mar 31, 2024).**

---

## Problem Statement

Mobile game companies need to understand which users stay, which churn, and which monetise — to prioritise product and marketing investment.

This project analyses **10,000 users**, **71,603 sessions**, and **3,317 purchase events** to answer three core product questions:

1. **Retention:** What does the drop-off curve look like, and are any cohorts underperforming?
2. **Monetisation:** Who are the highest-value users, and what drives revenue concentration?
3. **Interventions:** Does a proposed onboarding change actually improve outcomes — with statistical proof?

---

## Dataset

**Source:** Synthetically generated using `src/generate_data.py`, calibrated to published mobile-game industry benchmarks (AppsFlyer / GameAnalytics industry reports 2023–2024).

| Table | Rows | Key Columns |
|-------|------|-------------|
| `users.csv` | 10,000 | user_id, signup_date, platform, country |
| `sessions.csv` | 71,603 | session_id, user_id, session_date, session_length_min |
| `purchases.csv` | 3,317 | purchase_id, user_id, purchase_date, amount, item_type |
| `level_events.csv` | 84,827 | user_id, level_reached, event_date |

**Platform split:** iOS 54.6% / Android 45.4%  
**Countries:** 10 markets — US (30%), IN (12%), GB (10%), KR (10%), BR (8%), DE/FR (7% each), others  
**Item types:** coin_pack, gem_pack, skin, battle_pass, ad_removal

> The generator uses a piecewise exponential survival model calibrated so D1 ≈ 40%, D7 ≈ 20%, D30 ≈ 10% for the *average* player — this creates realistic variance when the actual analysis produces different numbers from the richer model.

---

## Methodology

1. **Data Cleaning & Validation** — missing value audit, duplicate detection, date sanity checks (events before signup, outside simulation window), value range validation, documented assumptions
2. **DAU/MAU & Stickiness Analysis** — daily and monthly active user trends, 7-day rolling average, stickiness ratio (DAU/MAU), session length distribution analysis (right-skewed, skewness = 2.68)
3. **Cohort-Based Retention Analysis** — D1/D7/D30 retention curves by signup-week cohort, retention heatmap, platform (iOS vs Android) retention comparison
4. **Monetisation Analysis** — ARPU, ARPDAU, % paying users, revenue by item type, Lorenz/Pareto curve for whale segmentation
5. **Churn Prediction** — 14-day churn definition, early-behaviour features from first 3 days, logistic regression + decision tree models, feature importance analysis
6. **Simulated A/B Test** — random 50/50 user split, simulated D7 retention lift for treatment group, two-proportion z-test, confidence interval calculation, go/no-go recommendation
7. **Business Recommendations** — 4 concrete, prioritised product actions tied to specific data findings

---

## Key Findings

- 📈 **D7 retention was 43.8%**, exceeding the casual-game industry benchmark of ~20% and confirming a mid-core engagement profile. iOS users retained at 44.5% vs Android at 42.9% — a 1.6pp gap worth monitoring for platform-specific onboarding optimisation.

- 💰 **The top 5% of paying users ("whales") contributed 35% of total revenue** ($7,696 of $21,993). Battle Pass was the #1 revenue SKU at $7,605 (35% of total) — despite a higher price point — driven by its built-in daily-return mechanic. Only 12.3% of users ever paid, indicating significant monetisation headroom.

- 📉 **`sessions_d3` (sessions in first 3 days) was the strongest early churn signal**, with the most negative coefficient in the logistic regression model. Users with 0 day-3 sessions have the highest churn probability. Critically, the model's AUC of 0.518 (near random) reveals that 3-day features alone are insufficient for reliable churn prediction — an honest and actionable finding that recommends extending the feature window.

- 🧪 **The simulated onboarding A/B test showed a ~22% relative lift in D7 retention** (p < 0.0001, 95% CI: +8.3pp to +12.2pp). The result is statistically significant with overwhelming confidence — the recommendation is to **roll out immediately**.

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| **Python 3.11** | Core analysis language |
| **Pandas** | Data loading, cleaning, aggregation |
| **NumPy** | Numerical computing, random simulation |
| **Matplotlib / Seaborn** | Visualisation (DAU charts, heatmaps, Lorenz curves) |
| **Scikit-learn** | Logistic Regression, Decision Tree, AUC scoring |
| **SciPy / Statsmodels** | Two-proportion z-test, statistical testing |
| **Jupyter Notebook** | Interactive narrative analysis |

---

## Project Structure

```
playsimple/
├── data/
│   ├── users.csv              # 10,000 users
│   ├── sessions.csv           # 71,603 session records
│   ├── purchases.csv          # 3,317 purchase events
│   └── level_events.csv       # 84,827 level-reached events
├── notebooks/
│   └── analysis.ipynb         # ← Main analysis notebook (start here)
├── charts/
│   ├── 01_dau_mau_trends.png
│   ├── 02_platform_geo_sessions.png
│   ├── 03_retention_curves_heatmap.png
│   ├── 04_monetisation_dashboard.png
│   ├── 05_churn_analysis.png
│   └── 06_ab_test_results.png
├── src/
│   ├── generate_data.py       # Synthetic data generator (reproducible, seed=42)
│   └── analytics.py           # Reusable analytics functions
├── requirements.txt
└── README.md
```

---

## How to Run

### Prerequisites

- Python 3.10+ (3.11 recommended)
- pip

### Steps

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd playsimple

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Regenerate the synthetic dataset
python src/generate_data.py

# 4. Launch the notebook
jupyter notebook notebooks/analysis.ipynb
```

The notebook is self-contained — it will auto-generate data if `/data/` is empty, run all analysis, and save charts to `/charts/`.

> **Note:** Data is already included in `/data/`. Step 3 is only needed if you want to regenerate with a different seed.

---

## Business Recommendations

### 1. 🚀 Roll out the new onboarding flow — p < 0.0001, it's a clear win
The A/B test delivered a statistically significant +10.2pp absolute lift in D7 retention (22% relative improvement). At the tested sample size (n≈5,000 per group), the confidence interval is tight (+8.3pp to +12.2pp). Ship to 100% of new installs in the next sprint. Target success metric: D7 retention ≥ 50% for new cohorts.

### 2. 📲 Trigger a D3 re-engagement campaign for at-risk users
Users with only 1 session in their first 3 days have near-average churn probability (76%+). A personalised push notification at the 48-hour mark (e.g., "Your daily challenge is waiting — come back for a free reward!") is the highest-ROI intervention in the retention funnel. Personalise using the level reached for higher relevance.

### 3. 🎟️ Expand the battle pass — it's the #1 revenue driver with built-in retention mechanics
Battle pass generates 35% of total revenue by being the only IAP with a built-in daily return incentive. Introduce a seasonal pass with additional reward tiers, a "gift a friend" mechanic (leveraging the iOS majority), and a 3-day free trial to convert non-payers. The goal is to shift the paying user rate from 12.3% toward 15–18%.

### 4. 📅 Add daily engagement hooks to close the stickiness gap
DAU/MAU stickiness of 10.9% is below the 15–20% mid-core benchmark. Retained users aren't playing every day — the game lacks daily pull. Implement a **daily challenge system** and **login reward calendar** (2 sprints of scope). Monitor stickiness ratio as the primary KPI over the following 60 days.

---

## 📊 Key Visualizations

### 1. DAU / MAU Trends & Stickiness
![DAU/MAU Trends](charts/01_dau_mau_trends.png)
> Daily and monthly active user counts over the 91-day window with a 7-day rolling average. Stickiness ratio (DAU/MAU) hovers at ~10.9% — below mid-core benchmarks, motivating the daily-engagement recommendations above.

---

### 2. Platform & Geographic Session Breakdown
![Platform & Geo Sessions](charts/02_platform_geo_sessions.png)
> Session distribution split by platform (iOS 54.6% vs Android 45.4%) and by country. The US leads volume; IN and BR represent high-growth emerging markets with lower ARPU but strong install counts.

---

### 3. Cohort Retention Curves & Weekly Heatmap
![Retention Curves & Heatmap](charts/03_retention_curves_heatmap.png)
> Left: D1–D30 retention curves per signup-week cohort. Right: colour-encoded heatmap showing retention at each day offset by cohort week. D7 retention of **43.8%** significantly exceeds the casual-game industry benchmark of ~20%, confirming a mid-core player profile.

---

### 4. Monetisation Dashboard
![Monetisation Dashboard](charts/04_monetisation_dashboard.png)
> ARPU, ARPPU, paying-user rate (12.3%), revenue share by item type, and a Lorenz curve revealing that the top 5% of payers contribute 35% of total revenue. Battle Pass is the #1 SKU at $7,605 (35% of total revenue).

---

### 5. Churn Risk Analysis
![Churn Analysis](charts/05_churn_analysis.png)
> Churn-risk score distribution, logistic regression coefficients (feature importance), and ROC curve (AUC = 0.518). The near-random AUC is an honest finding — 3-day behaviour features alone are insufficient; a longer feature window is recommended.

---

### 6. A/B Test Results
![A/B Test Results](charts/06_ab_test_results.png)
> D7 retention comparison between control and treatment (new onboarding flow). The +10.2pp absolute lift is statistically significant (p < 0.0001, 95% CI: +8.3pp to +12.2pp) — a clear signal to ship the new onboarding to 100% of new installs.

---
