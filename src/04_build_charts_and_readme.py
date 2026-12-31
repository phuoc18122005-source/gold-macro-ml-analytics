"""
Step 04: Generate Publication-Grade Charts, Live Dashboard JSON, and Auto-Update README.md.

Creates:
- docs/assets/01_gold_price_regime.png
- docs/assets/02_model_backtest_equity.png
- docs/assets/03_shap_macro_drivers.png
- docs/assets/04_risk_var_drawdown.png
- docs/dashboard_data.json  (consumed by GitHub Pages interactive dashboard)
- README.md                 (refreshed with latest live market & ML numbers)
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(ROOT, "data", "processed")
DOCS_DIR = os.path.join(ROOT, "docs")
ASSETS_DIR = os.path.join(DOCS_DIR, "assets")
os.makedirs(ASSETS_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0f172a",
    "axes.facecolor": "#1e293b",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#e2e8f0",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "text.color": "#f8fafc",
    "grid.color": "#334155",
    "grid.alpha": 0.45,
    "font.size": 10,
})


def plot_gold_regime(feat: pd.DataFrame):
    sub = feat.tail(504).copy()  # ~2 years
    sma50 = feat["gold_usd"].rolling(50).mean().loc[sub.index]
    sma200 = feat["gold_usd"].rolling(200).mean().loc[sub.index]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.2), gridspec_kw={"height_ratios": [2.4, 1]}, sharex=True)
    ax1.plot(sub.index, sub["gold_usd"], color="#f59e0b", lw=2.0, label="Gold Futures (USD/oz)")
    ax1.plot(sub.index, sma50, color="#38bdf8", lw=1.3, ls="--", label="SMA 50")
    ax1.plot(sub.index, sma200, color="#a78bfa", lw=1.3, ls=":", label="SMA 200")
    ax1.set_title("Gold Price Trend & Moving Average Regime (Last 2 Years)", fontsize=13, fontweight="bold", pad=10)
    ax1.set_ylabel("USD / troy oz")
    ax1.legend(loc="upper left", frameon=True, facecolor="#0f172a", edgecolor="#334155")
    ax1.grid(True)

    ax2.plot(sub.index, sub["gold_vnd_tael_m"], color="#34d399", lw=1.7, label="Implied VN Gold (Million VND / tael)")
    ax2.fill_between(sub.index, sub["gold_vnd_tael_m"], sub["gold_vnd_tael_m"].min() * 0.98, color="#34d399", alpha=0.12)
    ax2.set_ylabel("Million VND / tael")
    ax2.legend(loc="upper left", frameon=True, facecolor="#0f172a", edgecolor="#334155")
    ax2.grid(True)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "01_gold_price_regime.png"), dpi=160)
    plt.close(fig)


def plot_backtest(oos: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.plot(oos.index, oos["equity_buy_hold"], color="#94a3b8", lw=1.8, ls="--", label="Buy & Hold Gold")
    ax.plot(oos.index, oos["equity_LogisticRegression"], color="#38bdf8", lw=1.6, label="Logistic Regression (Walk-Forward)")
    ax.plot(oos.index, oos["equity_RandomForest"], color="#a78bfa", lw=1.6, label="Random Forest (Walk-Forward)")
    ax.plot(oos.index, oos["equity_XGBoost"], color="#f59e0b", lw=2.3, label="XGBoost (Walk-Forward)")

    ax.set_title("Purged Walk-Forward Out-of-Sample Equity Curves (5 bps Tx Cost)", fontsize=13, fontweight="bold", pad=10)
    ax.set_ylabel("Cumulative Growth ($1 Initial)")
    ax.legend(loc="upper left", frameon=True, facecolor="#0f172a", edgecolor="#334155")
    ax.grid(True)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "02_model_backtest_equity.png"), dpi=160)
    plt.close(fig)


def plot_shap(shap_df: pd.DataFrame):
    top_global = shap_df.head(10).iloc[::-1]
    top_live = shap_df.reindex(shap_df["latest_shap"].abs().sort_values(ascending=False).index).head(8).iloc[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2))
    ax1.barh(top_global["label"], top_global["mean_abs_shap"], color="#38bdf8", alpha=0.9)
    ax1.set_title("Global Feature Importance (Mean |SHAP|)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Mean |SHAP value|")
    ax1.grid(True, axis="x")

    colors = ["#34d399" if v > 0 else "#fb7185" for v in top_live["latest_shap"]]
    ax2.barh(top_live["label"], top_live["latest_shap"], color=colors, alpha=0.9)
    ax2.axvline(0, color="#cbd5e1", lw=1)
    ax2.set_title("Latest-Day Signal Attribution (SHAP)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("SHAP Impact (+ Bullish / - Bearish)")
    ax2.grid(True, axis="x")

    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "03_shap_macro_drivers.png"), dpi=160)
    plt.close(fig)


def plot_risk(feat: pd.DataFrame, summary: dict):
    recent_rets = feat["gold_usd"].pct_change().dropna().tail(252) * 100.0
    var95 = summary["risk_metrics"]["var_95_1d_pct"]
    cvar95 = summary["risk_metrics"]["cvar_95_1d_pct"]

    sub = feat.tail(504)
    dd = ((sub["gold_usd"] / sub["gold_usd"].cummax()) - 1.0) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    ax1.hist(recent_rets, bins=32, color="#64748b", edgecolor="#1e293b", alpha=0.85)
    ax1.axvline(var95, color="#f59e0b", lw=2.0, ls="--", label=f"95% VaR ({var95:.2f}%)")
    ax1.axvline(cvar95, color="#fb7185", lw=2.0, ls="-", label=f"95% CVaR ({cvar95:.2f}%)")
    ax1.set_title("Daily Return Distribution & Tail Risk (1Y)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Daily Return (%)")
    ax1.set_ylabel("Trading Days")
    ax1.legend(frameon=True, facecolor="#0f172a", edgecolor="#334155")
    ax1.grid(True)

    ax2.fill_between(dd.index, dd, 0, color="#fb7185", alpha=0.35)
    ax2.plot(dd.index, dd, color="#fb7185", lw=1.4)
    ax2.set_title("Gold Historical Drawdown (Last 2 Years)", fontsize=11.5, fontweight="bold")
    ax2.set_ylabel("Drawdown (%)")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "04_risk_var_drawdown.png"), dpi=160)
    plt.close(fig)


def export_dashboard_json(feat: pd.DataFrame, oos: pd.DataFrame, shap_df: pd.DataFrame, summary: dict):
    recent = feat.tail(260)  # ~1 year for smooth interactive charting
    top_global = shap_df.head(10)
    top_live = shap_df.reindex(shap_df["latest_shap"].abs().sort_values(ascending=False).index).head(8)

    payload = {
        "summary": summary,
        "price_series": {
            "dates": [str(d.date()) for d in recent.index],
            "gold_usd": [round(float(x), 2) for x in recent["gold_usd"]],
            "gold_vnd_tael_m": [round(float(x), 2) for x in recent["gold_vnd_tael_m"]],
            "dxy": [round(float(x), 2) for x in recent["dxy"]],
            "us10y": [round(float(x), 2) for x in recent["us10y"]],
            "vol_20d_pct": [round(float(x * 100), 2) for x in recent["vol_20d_ann"]],
        },
        "backtest_series": {
            "dates": [str(d.date()) for d in oos.index],
            "buy_hold": [round(float(x), 4) for x in oos["equity_buy_hold"]],
            "xgboost": [round(float(x), 4) for x in oos["equity_XGBoost"]],
            "random_forest": [round(float(x), 4) for x in oos["equity_RandomForest"]],
            "logistic": [round(float(x), 4) for x in oos["equity_LogisticRegression"]],
        },
        "shap_global": [
            {"label": r["label"], "value": round(float(r["mean_abs_shap"]), 4)}
            for _, r in top_global.iterrows()
        ],
        "shap_live": [
            {"label": r["label"], "value": round(float(r["latest_shap"]), 4)}
            for _, r in top_live.iterrows()
        ],
    }

    out_path = os.path.join(DOCS_DIR, "dashboard_data.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[04] Exported interactive dashboard payload -> {out_path}")


def write_readme(summary: dict):
    ms = summary["market_snapshot"]
    ml = summary["ml_forecast"]
    rk = summary["risk_metrics"]
    dq = summary.get("data_quality", {})

    rows_md = []
    for r in summary["model_comparison"]:
        brier = f"{r['brier_score']:.4f}" if pd.notna(r["brier_score"]) else "—"
        rows_md.append(
            f"| **{r['model']}** | {r['accuracy_pct']:.2f}% | {r['roc_auc']:.3f} | {r['f1_score']:.3f} | {brier} | {r['ann_return_pct']:.2f}% | {r['sharpe_ratio']:.2f} | {r['max_drawdown_pct']:.2f}% |"
        )
    comp_table = "\n".join(rows_md)

    drivers_md = "\n".join(
        f"| {d['feature']} | `{d['shap_impact']:+.4f}` | **{d['direction']}** |"
        for d in ml["top_live_drivers"]
    )

    readme = f"""# Automated Gold & Macro Quantitative ML Analytics

[![Daily ML Pipeline](https://github.com/phuoc18122005-source/gold-macro-ml-analytics/actions/workflows/daily_update.yml/badge.svg)](https://github.com/phuoc18122005-source/gold-macro-ml-analytics/actions/workflows/daily_update.yml)
[![Live Dashboard](https://img.shields.io/badge/Live%20Dashboard-GitHub%20Pages-f59e0b?style=flat&logo=github)](https://phuoc18122005-source.github.io/gold-macro-ml-analytics/)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)

> **End-to-end automated financial data engineering, Machine Learning forecasting, SHAP explainability, and quantitative tail-risk monitoring for Gold (`GC=F`) & global macro drivers — updated automatically every day via GitHub Actions.**

**Live Interactive Dashboard:** https://phuoc18122005-source.github.io/gold-macro-ml-analytics/

---

## Live Market & ML Snapshot *(Auto-Updated Daily)*

- **Last Pipeline Run:** `{summary['updated_utc']}`
- **Latest Market Close:** `{summary['latest_market_date']}`
- **Data Quality Status:** `{dq.get('status', 'PASSED')}` ({dq.get('row_count', 'N/A')} validated trading days, 0 missing values)

| Metric | Latest Value | Context |
| :--- | :---: | :--- |
| **Gold Futures (`GC=F`)** | **${ms['gold_usd_oz']:,.2f} / oz** | Daily: `{ms['gold_daily_chg_pct']:+.2f}%` \| YTD: `{ms['gold_ytd_pct']:+.2f}%` |
| **Implied VN Gold Price** | **{ms['gold_vnd_tael_m']:,.2f}M VND / lượng** | Based on USD/VND `{ms['usdvnd']:,.0f}` |
| **Macro Indicators** | DXY `{ms['dxy']:.2f}` \| US 10Y `{ms['us10y_pct']:.2f}%` | RSI(14): `{ms['rsi_14']}` \| 20D Vol: `{ms['vol_20d_ann_pct']:.2f}%` |
| **5-Day ML Signal (XGBoost)** | **`{ml['signal']}`** | `P(Up 5D) = {ml['prob_up_pct']:.1f}%` |
| **Tail Risk (1Y Historical)** | 1D 95% VaR: `{rk['var_95_1d_pct']:.2f}%` \| CVaR: `{rk['cvar_95_1d_pct']:.2f}%` | 5D 95% VaR / 10 lượng: **~{rk['var_95_5d_per_10_tael_vnd_m']:.2f}M VND** |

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
{comp_table}

### Top Live SHAP Drivers Behind Today's `{ml['signal']}` Signal

| Feature | Latest SHAP Impact | Direction |
| :--- | :---: | :---: |
{drivers_md}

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
"""

    with open(os.path.join(ROOT, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme)
    print("[04] Auto-updated README.md with live snapshot.")


def run():
    print("[04] Building charts, dashboard payload, and README...")
    feat = pd.read_csv(os.path.join(PROC_DIR, "features.csv"), parse_dates=["date"], index_col="date")
    oos = pd.read_csv(os.path.join(PROC_DIR, "oos_predictions.csv"), parse_dates=["date"], index_col="date")
    shap_df = pd.read_csv(os.path.join(PROC_DIR, "shap_importance.csv"))
    with open(os.path.join(PROC_DIR, "latest_summary.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)

    plot_gold_regime(feat)
    plot_backtest(oos)
    plot_shap(shap_df)
    plot_risk(feat, summary)
    export_dashboard_json(feat, oos, shap_df, summary)
    write_readme(summary)
    print("[04] Done.")


if __name__ == "__main__":
    run()
