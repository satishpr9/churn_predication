# Enterprise SaaS Customer Churn & Retention Intelligence

A hands-on, industry-grade Data Science project designed to practice the full production lifecycle used in real companies:

1. **Business Framing & Leakage Prevention**: Defining observation vs. prediction windows (`snapshot_date` + 30-day churn horizon) and ROI-based decision thresholds.
2. **Multi-Table Messy Data**: Working across relational tables (`customers`, `subscriptions`, `usage_events`, `support_tickets`) with missing values, duplicates, outliers, and billing anomalies.
3. **EDA & Statistical Testing**: Cohort retention, hypothesis testing (Chi-square, Mann-Whitney U), and effect sizes.
4. **Temporal Feature Engineering**: Point-in-time aggregations (7d/14d/30d/90d), usage velocity/decay ratios, payment-failure streaks, and strict anti-leakage checks.
5. **Validation, Modeling & Calibration**: Out-of-time (OOT) validation, `ColumnTransformer` + `Pipeline`, LightGBM/XGBoost, Optuna tuning, and probability calibration.
6. **Business ROI & Explainability**: PR-AUC, Top-Decile Lift, profit-maximizing probability threshold, SHAP global/local drivers, and Population Stability Index (PSI) drift check.
7. **Production Packaging**: Automated `pytest` suite (including leakage tests) and a FastAPI `/predict` service.

## Project Layout

```text
enterprise-churn-ds/
├── data/
│   ├── raw/            # Multi-table raw CSV extracts (warehouse simulation)
│   └── processed/      # Leakage-free feature tables
├── src/churn_ds/       # Modular Python package
├── notebooks/          # Optional interactive exploration
├── tests/              # Unit, schema, and leakage tests
├── artifacts/          # Saved model pipelines & calibrators
└── reports/            # EDA figures, SHAP plots, ROI curves
```
