"""
Step 03: Purged Walk-Forward ML Training, Backtesting, SHAP Explainability & Risk Analytics.

Models compared strictly out-of-sample (expanding window, purged by HORIZON=5 days):
1. Logistic Regression (L2 regularized linear baseline)
2. Random Forest Classifier
3. XGBoost Classifier

Outputs:
- data/processed/oos_predictions.csv   (out-of-sample probabilities & backtest equity curves)
- data/processed/model_comparison.csv  (classification & financial backtest metrics)
- data/processed/shap_importance.csv   (global mean |SHAP| + latest-day SHAP attribution)
- data/processed/latest_summary.json   (live KPIs, ML signal, VaR/CVaR risk metrics)
"""

import json
import os
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(ROOT, "data", "processed")
RAW_DQ = os.path.join(ROOT, "data", "raw", "data_quality_report.json")
FEAT_CSV = os.path.join(PROC_DIR, "features.csv")

HORIZON = 5
STEP_DAYS = 20        # Retrain every ~1 trading month
MIN_TRAIN_ROWS = 500  # Minimum ~2 years of history before first OOS prediction
TX_COST_BPS = 5.0     # 5 bps transaction cost per trade switch

NON_FEATURE_COLS = {
    "gold_usd", "gold_vnd_tael_m", "dxy", "us10y", "usdvnd",
    "target_ret_5d", "target_up_5d",
}

FEATURE_LABELS = {
    "gold_ret_1d": "Gold 1D Return",
    "gold_ret_5d": "Gold 5D Momentum",
    "gold_ret_10d": "Gold 10D Momentum",
    "gold_ret_20d": "Gold 20D Momentum",
    "gold_vs_sma10": "Gold vs SMA(10)",
    "gold_vs_sma50": "Gold vs SMA(50)",
    "gold_vs_sma200": "Gold vs SMA(200)",
    "sma10_vs_sma50": "SMA(10)/SMA(50) Trend",
    "rsi_14": "RSI (14D)",
    "macd_hist_pct": "MACD Histogram (%)",
    "vol_10d_ann": "10D Realized Vol",
    "vol_20d_ann": "20D Realized Vol",
    "vol_ratio_10_60": "Vol Regime (10D/60D)",
    "bb_zscore_20d": "Bollinger Z-Score (20D)",
    "dxy_ret_5d": "USD Index (DXY) 5D Chg",
    "dxy_ret_20d": "USD Index (DXY) 20D Chg",
    "us10y_level": "US 10Y Treasury Yield",
    "us10y_chg_5d": "US 10Y Yield 5D Chg",
    "us10y_chg_20d": "US 10Y Yield 20D Chg",
    "sp500_ret_5d": "S&P 500 5D Return",
    "sp500_ret_20d": "S&P 500 20D Return",
    "oil_ret_5d": "WTI Oil 5D Return",
    "usdvnd_ret_20d": "USD/VND 20D Return",
    "corr_gold_dxy_20d": "Gold-DXY 20D Corr",
    "corr_gold_sp500_20d": "Gold-S&P500 20D Corr",
    "corr_gold_oil_20d": "Gold-Oil 20D Corr",
    "month_sin": "Seasonality (Sin)",
    "month_cos": "Seasonality (Cos)",
}


def build_models():
    return {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.3, max_iter=1000, random_state=42)),
        ]),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=15,
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=180,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            eval_metric="logloss",
            random_state=42,
            n_jobs=2,
        ),
    }


def compute_backtest_metrics(daily_rets: pd.Series, signal: pd.Series) -> dict:
    # Signal decided at close of day t applies to day t+1 return (strictly causal)
    pos = signal.shift(1).fillna(0.0)
    turnover = pos.diff().abs().fillna(0.0)
    strat_ret = pos * daily_rets - turnover * (TX_COST_BPS / 10000.0)

    equity = (1.0 + strat_ret).cumprod()
    n_days = len(strat_ret)
    ann_ret = (equity.iloc[-1] ** (252.0 / max(n_days, 1))) - 1.0
    ann_vol = strat_ret.std() * np.sqrt(252.0)
    sharpe = (ann_ret / ann_vol) if ann_vol > 0 else 0.0
    running_max = equity.cummax()
    max_dd = ((equity / running_max) - 1.0).min()
    win_rate = (strat_ret[pos > 0] > 0).mean() if (pos > 0).any() else 0.0

    return {
        "equity": equity,
        "ann_return_pct": round(float(ann_ret * 100), 2),
        "ann_vol_pct": round(float(ann_vol * 100), 2),
        "sharpe_ratio": round(float(sharpe), 2),
        "max_drawdown_pct": round(float(max_dd * 100), 2),
        "daily_win_rate_pct": round(float(win_rate * 100), 2),
        "time_in_market_pct": round(float(pos.mean() * 100), 1),
    }


def run() -> dict:
    print("[03] Running Purged Walk-Forward ML & Risk Analytics...")
    df = pd.read_csv(FEAT_CSV, parse_dates=["date"], index_col="date").sort_index()
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]

    labeled = df.dropna(subset=["target_up_5d"]).copy()
    X_all = labeled[feature_cols]
    y_all = labeled["target_up_5d"].astype(int)

    # Purged Expanding-Window Walk-Forward CV across recent ~600 trading days
    n_total = len(labeled)
    start_oos = max(MIN_TRAIN_ROWS, n_total - 600)
    oos_dates = labeled.index[start_oos:]
    probs = {name: pd.Series(index=oos_dates, dtype=float) for name in build_models().keys()}

    print(f"  - Labeled samples: {n_total} | OOS evaluation window: {oos_dates[0].date()} -> {oos_dates[-1].date()} ({len(oos_dates)} days)")

    for t in range(start_oos, n_total, STEP_DAYS):
        train_end = t - HORIZON  # Purge HORIZON days to eliminate target overlap leakage
        test_end = min(t + STEP_DAYS, n_total)
        X_tr, y_tr = X_all.iloc[:train_end], y_all.iloc[:train_end]
        X_te = X_all.iloc[t:test_end]
        idx_te = X_te.index

        for name, model in build_models().items():
            model.fit(X_tr, y_tr)
            probs[name].loc[idx_te] = model.predict_proba(X_te)[:, 1]

    oos_df = pd.DataFrame(index=oos_dates)
    oos_df["gold_usd"] = labeled.loc[oos_dates, "gold_usd"]
    oos_df["gold_daily_ret"] = labeled.loc[oos_dates, "gold_usd"].pct_change().fillna(0.0)
    oos_df["target_up_5d"] = y_all.loc[oos_dates]

    # Buy & Hold benchmark
    bh_metrics = compute_backtest_metrics(oos_df["gold_daily_ret"], pd.Series(1.0, index=oos_dates))
    oos_df["equity_buy_hold"] = bh_metrics["equity"]

    comparison_rows = [
        {
            "model": "Buy & Hold (Benchmark)",
            "accuracy_pct": round(float(oos_df["target_up_5d"].mean() * 100), 2),
            "roc_auc": 0.500,
            "f1_score": round(float(f1_score(oos_df["target_up_5d"], np.ones(len(oos_df)))), 3),
            "brier_score": np.nan,
            "ann_return_pct": bh_metrics["ann_return_pct"],
            "ann_vol_pct": bh_metrics["ann_vol_pct"],
            "sharpe_ratio": bh_metrics["sharpe_ratio"],
            "max_drawdown_pct": bh_metrics["max_drawdown_pct"],
            "time_in_market_pct": 100.0,
        }
    ]

    for name, p in probs.items():
        oos_df[f"prob_{name}"] = p
        pred_cls = (p >= 0.50).astype(int)
        bt = compute_backtest_metrics(oos_df["gold_daily_ret"], pred_cls.astype(float))
        oos_df[f"equity_{name}"] = bt["equity"]

        row = {
            "model": name,
            "accuracy_pct": round(float(accuracy_score(oos_df["target_up_5d"], pred_cls) * 100), 2),
            "roc_auc": round(float(roc_auc_score(oos_df["target_up_5d"], p)), 3),
            "f1_score": round(float(f1_score(oos_df["target_up_5d"], pred_cls)), 3),
            "brier_score": round(float(brier_score_loss(oos_df["target_up_5d"], p)), 4),
            "ann_return_pct": bt["ann_return_pct"],
            "ann_vol_pct": bt["ann_vol_pct"],
            "sharpe_ratio": bt["sharpe_ratio"],
            "max_drawdown_pct": bt["max_drawdown_pct"],
            "time_in_market_pct": bt["time_in_market_pct"],
        }
        comparison_rows.append(row)
        print(f"  - {name:18s}: Acc={row['accuracy_pct']:5.2f}% | AUC={row['roc_auc']:.3f} | Sharpe={row['sharpe_ratio']:.2f} | MaxDD={row['max_drawdown_pct']:.2f}%")

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(os.path.join(PROC_DIR, "model_comparison.csv"), index=False)
    oos_df.index.name = "date"
    oos_df.to_csv(os.path.join(PROC_DIR, "oos_predictions.csv"))

    # Final Production XGBoost Fit on ALL labeled data for live signal + SHAP
    final_xgb = build_models()["XGBoost"]
    final_xgb.fit(X_all, y_all)

    latest_row = df.iloc[[-1]]
    latest_X = latest_row[feature_cols]
    live_prob_up = float(final_xgb.predict_proba(latest_X)[0, 1])

    if live_prob_up >= 0.55:
        signal_label = "BULLISH"
    elif live_prob_up <= 0.45:
        signal_label = "BEARISH"
    else:
        signal_label = "NEUTRAL"

    # SHAP Explainability
    explainer = shap.TreeExplainer(final_xgb)
    shap_vals_hist = explainer.shap_values(X_all.tail(400))
    shap_vals_latest = explainer.shap_values(latest_X)[0]

    shap_df = pd.DataFrame({
        "feature": feature_cols,
        "label": [FEATURE_LABELS.get(c, c) for c in feature_cols],
        "mean_abs_shap": np.abs(shap_vals_hist).mean(axis=0),
        "latest_shap": shap_vals_latest,
        "latest_value": latest_X.iloc[0].values,
    }).sort_values("mean_abs_shap", ascending=False)
    shap_df.to_csv(os.path.join(PROC_DIR, "shap_importance.csv"), index=False)

    # Quantitative Risk Metrics (last 252 trading days ~ 1 year)
    recent_rets = df["gold_usd"].pct_change().dropna().tail(252)
    var_95_1d = float(np.percentile(recent_rets, 5))
    var_99_1d = float(np.percentile(recent_rets, 1))
    cvar_95_1d = float(recent_rets[recent_rets <= var_95_1d].mean())
    cvar_99_1d = float(recent_rets[recent_rets <= var_99_1d].mean())

    recent_5d_rets = df["gold_usd"].pct_change(HORIZON).dropna().tail(252)
    var_95_5d = float(np.percentile(recent_5d_rets, 5))
    cvar_95_5d = float(recent_5d_rets[recent_5d_rets <= var_95_5d].mean())

    # Full-period drawdown
    gold_peak = df["gold_usd"].cummax()
    dd_series = (df["gold_usd"] / gold_peak) - 1.0
    current_dd = float(dd_series.iloc[-1])

    latest_gold_usd = float(latest_row["gold_usd"].iloc[0])
    latest_gold_vnd_m = float(latest_row["gold_vnd_tael_m"].iloc[0])
    prev_gold_usd = float(df["gold_usd"].iloc[-2])
    daily_chg_pct = ((latest_gold_usd / prev_gold_usd) - 1.0) * 100.0
    ytd_mask = df.index.year == df.index[-1].year
    ytd_ret_pct = ((latest_gold_usd / float(df.loc[ytd_mask, "gold_usd"].iloc[0])) - 1.0) * 100.0

    # Portfolio risk in VND for a 10-tael gold position
    pos_10_tael_vnd_m = 10.0 * latest_gold_vnd_m
    var_95_5d_vnd_m = abs(var_95_5d) * pos_10_tael_vnd_m

    dq_info = {}
    if os.path.exists(RAW_DQ):
        with open(RAW_DQ, "r", encoding="utf-8") as f:
            dq_info = json.load(f)

    summary = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "latest_market_date": str(df.index[-1].date()),
        "market_snapshot": {
            "gold_usd_oz": round(latest_gold_usd, 2),
            "gold_daily_chg_pct": round(daily_chg_pct, 2),
            "gold_ytd_pct": round(ytd_ret_pct, 2),
            "gold_vnd_tael_m": round(latest_gold_vnd_m, 2),
            "usdvnd": round(float(latest_row["usdvnd"].iloc[0]), 0),
            "dxy": round(float(latest_row["dxy"].iloc[0]), 2),
            "us10y_pct": round(float(latest_row["us10y"].iloc[0]), 2),
            "rsi_14": round(float(latest_row["rsi_14"].iloc[0]), 1),
            "vol_20d_ann_pct": round(float(latest_row["vol_20d_ann"].iloc[0] * 100), 2),
        },
        "ml_forecast": {
            "horizon_trading_days": HORIZON,
            "model_used": "XGBoost Classifier",
            "prob_up_pct": round(live_prob_up * 100, 1),
            "signal": signal_label,
            "top_live_drivers": [
                {
                    "feature": r["label"],
                    "shap_impact": round(float(r["latest_shap"]), 4),
                    "direction": "Bullish" if r["latest_shap"] > 0 else "Bearish",
                }
                for _, r in shap_df.reindex(shap_df["latest_shap"].abs().sort_values(ascending=False).index).head(6).iterrows()
            ],
        },
        "risk_metrics": {
            "var_95_1d_pct": round(var_95_1d * 100, 2),
            "cvar_95_1d_pct": round(cvar_95_1d * 100, 2),
            "var_99_1d_pct": round(var_99_1d * 100, 2),
            "cvar_99_1d_pct": round(cvar_99_1d * 100, 2),
            "var_95_5d_pct": round(var_95_5d * 100, 2),
            "cvar_95_5d_pct": round(cvar_95_5d * 100, 2),
            "current_drawdown_pct": round(current_dd * 100, 2),
            "var_95_5d_per_10_tael_vnd_m": round(var_95_5d_vnd_m, 2),
        },
        "model_comparison": comparison_rows,
        "data_quality": dq_info,
    }

    out_json = os.path.join(PROC_DIR, "latest_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[03] Live 5D Signal: {signal_label} (P(Up)={live_prob_up*100:.1f}%) | Saved {out_json}")
    return summary


if __name__ == "__main__":
    run()
