# Automated Gold & Macro Quantitative ML Analytics

[![Daily ML Pipeline](https://github.com/phuoc18122005-source/gold-macro-ml-analytics/actions/workflows/daily_update.yml/badge.svg)](https://github.com/phuoc18122005-source/gold-macro-ml-analytics/actions/workflows/daily_update.yml)
[![Live Dashboard](https://img.shields.io/badge/Live%20Dashboard-GitHub%20Pages-f59e0b?style=flat&logo=github)](https://phuoc18122005-source.github.io/gold-macro-ml-analytics/)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)

> **End-to-end automated financial data engineering, Machine Learning forecasting, SHAP explainability, and quantitative tail-risk monitoring for Gold (`GC=F`) & global macro drivers — updated automatically every day via GitHub Actions.**

**Live Interactive Dashboard:** https://phuoc18122005-source.github.io/gold-macro-ml-analytics/

---

## Live Market & ML Snapshot *(Auto-Updated Daily)*

- **Last Pipeline Run:** `2026-12-31 08:34 UTC`
- **Latest Market Close:** `2026-12-31`
- **Data Quality Status:** `PASSED` (2264 validated trading days, 0 missing values)

| Metric | Latest Value | Context |
| :--- | :---: | :--- |
| **Gold Futures (`GC=F`)** | **$3,572.00 / oz** | Daily: `+1.09%` \| YTD: `-17.50%` |
| **Implied VN Gold Price** | **111.69M VND / lượng** | Based on USD/VND `25,935` |
| **Macro Indicators** | DXY `107.14` \| US 10Y `5.06%` | RSI(14): `39.8` \| 20D Vol: `21.66%` |
| **5-Day ML Signal (XGBoost)** | **`BEARISH`** | `P(Up 5D) = 21.3%` |
| **Tail Risk (1Y Historical)** | 1D 95% VaR: `-3.01%` \| CVaR: `-4.27%` | 5D 95% VaR / 10 lượng: **~76.17M VND** |

---

## Why This Project Matters (DS + Finance + DA)

1. **Automated Daily ETL & Data Validation (`01_fetch_and_validate.py`):** Pulls live daily data for Gold (`GC=F`), US Dollar Index (`DX-Y.NYB`), US 10Y Treasury Yield (`^TNX`), S&P 500 (`^GSPC`), WTI Crude Oil (`CL=F`), and `USD/VND` (`VND=X`), enforcing automated null/duplicate/positivity checks.
2. **Domain-Driven Feature Engineering (`02_feature_engineering.py`):** Builds 28 strictly causal momentum, volatility regime, oscillator (RSI, MACD, Bollinger Z-score), and cross-asset macro correlation features with **zero look-ahead bias**.
3. **Purged Walk-Forward ML & Backtesting (`03_train_evaluate_ml.py`):** Evaluates Logistic Regression, Random Forest, and XGBoost using an **expanding-window purged walk-forward split** (5-day purge gap to prevent target overlap) with realistic 5 bps transaction costs.
4. **SHAP Explainability & Risk Quantification:** Translates black-box tree predictions into transparent macro drivers via `shap.TreeExplainer`, alongside 95%/99% Value-at-Risk (VaR) and Expected Shortfall (CVaR).

---

## Walk-Forward Out-of-Sample Model Comparison

| Model | Accuracy | ROC-AUC | F1-Score | Brier | Ann. Return | Sharpe | Max Drawdown |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Buy & Hold (Benchmark)** | 57.67% | 0.500 | 0.732 | — | 18.13% | 0.76 | -33.90% |
| **LogisticRegression** | 52.00% | 0.504 | 0.604 | 0.2647 | 7.94% | 0.45 | -30.64% |
| **RandomForest** | 51.50% | 0.460 | 0.651 | 0.2562 | 9.12% | 0.44 | -34.13% |
| **XGBoost** | 50.67% | 0.461 | 0.622 | 0.2786 | 1.49% | 0.08 | -35.53% |

### Top Live SHAP Drivers Behind Today's `BEARISH` Signal

| Feature | Latest SHAP Impact | Direction |
| :--- | :---: | :---: |
| US 10Y Treasury Yield | `-1.3917` | **Bearish** |
| Seasonality (Cos) | `+0.1988` | **Bullish** |
| USD Index (DXY) 20D Chg | `-0.1596` | **Bearish** |
| Gold vs SMA(200) | `+0.1523` | **Bullish** |
| S&P 500 5D Return | `-0.1448` | **Bearish** |
| Gold-DXY 20D Corr | `-0.0925` | **Bearish** |

---

## Visual Analytics *(Auto-Generated Daily)*

### 1. Gold Price Trend & Implied Vietnam Tael Price
![Gold Price Regime](docs/assets/01_gold_price_regime.png)

### 2. Purged Walk-Forward Strategy Equity Curve vs. Buy & Hold
![Walk-Forward Backtest](docs/assets/02_model_backtest_equity.png)

### 3. Global & Live SHAP Macro Attribution
![SHAP Drivers](docs/assets/03_shap_macro_drivers.png)

### 4. Tail Risk (95% VaR / CVaR) & Historical Drawdown
![Risk Analytics](docs/assets/04_risk_var_drawdown.png)

---

## System Architecture

```text
Yahoo Finance (Daily Close: GC=F, DXY, ^TNX, ^GSPC, CL=F, VND=X)
        │
        ▼  [GitHub Actions Cron: Daily 00:30 UTC / 07:30 VN]
src/01_fetch_and_validate.py   ──► data/raw/gold_macro_raw.csv + data_quality_report.json
        │
        ▼
src/02_feature_engineering.py  ──► 28 Causal Technical & Macro Features (data/processed/features.csv)
        │
        ▼
src/03_train_evaluate_ml.py    ──► Purged Walk-Forward CV (LR, RF, XGBoost) + SHAP + VaR/CVaR
        │
        ▼
src/04_build_charts_and_readme.py ─► Auto-updated Charts, README.md & GitHub Pages Dashboard
```

---

## Author

**Phan Thị Như Phước** — Quantitative Finance & Data Science Student (UFM)  
- GitHub: [@phuoc18122005-source](https://github.com/phuoc18122005-source)  
- Portfolio: https://phuoc18122005-source.github.io/da-portfolio/

*Disclaimer: This project is built strictly for quantitative research, data engineering, and educational portfolio demonstration — not financial advice.*
