# Analyzing Customer Behavior for E-commerce Insights
### Npontu Technologies — Intelligent Systems Services Engineer Assignment

This submission is a complete, reproducible solution to the assignment. It covers
data generation, EDA, cleaning, feature engineering, predictive modelling
(customer churn), a big-data streaming design, insights and business
recommendations.

---

## Contents

| File | Description |
|------|-------------|
| `generate_data.py` | Synthetic data generator. Produces the four CSV tables with deliberately injected data-quality issues and a latent churn signal. |
| `ecommerce_customer_analysis.ipynb` | The main deliverable — a fully executed Jupyter notebook with all analysis, code comments, plots and outputs. |
| `E-commerce_Customer_Analysis_Report.docx` | Professional written report summarising methodology, results and recommendations. |
| `data/` | Generated CSVs: `customers.csv`, `products.csv`, `transactions.csv`, `events.csv`. |
| `requirements.txt` | Python dependencies. |

---

## How to run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate the synthetic dataset (writes to ./data)
python generate_data.py --customers 20000 --seed 42 --outdir data

# 3. Open and run the notebook top-to-bottom
jupyter notebook ecommerce_customer_analysis.ipynb
```

The notebook expects the CSVs in `./data`. The generator is seeded
(`--seed 42`) so results are fully reproducible.

---

## Approach summary

- **EDA first, then cleaning** so cleaning decisions are evidence-driven.
- **RFM + behavioural feature set** — recency, frequency, monetary value enriched
  with clickstream engagement and demographics.
- **Churn prediction** as the modelling task; the model output is a ranked list of
  at-risk customers that feeds retention activity.
- **No data leakage** — `recency` defines the label and is therefore excluded
  from the model features.
- **Cross-validated** ensemble model, ROC-AUC ≈ 0.86 (5-fold, stable).
- **Big-data design** — a Kafka → stream-processor → Elasticsearch / Grafana
  architecture, with an in-process simulation of the Kafka producer/consumer
  pattern for real-time churn scoring.

## Modelling choice

Customer **churn** was selected over recommendations or sales forecasting because
its output is the most directly actionable: a prioritised list of customers to
target with retention offers, with clear, measurable business value.
