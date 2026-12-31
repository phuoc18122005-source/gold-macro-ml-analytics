"""
Step 02: Domain-Driven Financial & Macro Feature Engineering (Zero Look-Ahead Bias).

Constructs strictly causal features at day t using only data <= t:
- Momentum & Trend: 1D/5D/10D/20D log returns, SMA(10/50/200) ratios, RSI(14), MACD histogram
- Volatility & Regime: 10D/20D/60D realized volatility, volatility ratio, Bollinger z-score
- Cross-Asset Macro Drivers: DXY, US 10Y Yield, S&P 500, WTI Oil returns & rolling 20D correlations
- Target (for training only): 5-trading-day forward return & binary direction (Up=1, Down=0)
"""

import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_CSV = os.path.join(ROOT, "data", "raw", "gold_macro_raw.csv")
PROC_DIR = os.path.join(ROOT, "data", "processed")
os.makedirs(PROC_DIR, exist_ok=True)

HORIZON = 5  # 5-trading-day (1-week) forward prediction horizon


def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def run() -> pd.DataFrame:
    print("[02] Engineering financial & macro features...")
    df = pd.read_csv(RAW_CSV, parse_dates=["date"], index_col="date").sort_index()
    feat = pd.DataFrame(index=df.index)

    gold = df["gold_usd"]
    ret1 = np.log(gold / gold.shift(1))

    # 1. Gold Momentum & Trend
    feat["gold_ret_1d"] = ret1
    feat["gold_ret_5d"] = np.log(gold / gold.shift(5))
    feat["gold_ret_10d"] = np.log(gold / gold.shift(10))
    feat["gold_ret_20d"] = np.log(gold / gold.shift(20))

    sma10 = gold.rolling(10).mean()
    sma50 = gold.rolling(50).mean()
    sma200 = gold.rolling(200).mean()
    feat["gold_vs_sma10"] = (gold / sma10) - 1.0
    feat["gold_vs_sma50"] = (gold / sma50) - 1.0
    feat["gold_vs_sma200"] = (gold / sma200) - 1.0
    feat["sma10_vs_sma50"] = (sma10 / sma50) - 1.0

    # Oscillators
    feat["rsi_14"] = compute_rsi(gold, 14)
    ema12 = gold.ewm(span=12, adjust=False).mean()
    ema26 = gold.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    feat["macd_hist_pct"] = (macd - macd_sig) / gold

    # 2. Volatility & Mean-Reversion Regime
    vol10 = ret1.rolling(10).std() * np.sqrt(252)
    vol20 = ret1.rolling(20).std() * np.sqrt(252)
    vol60 = ret1.rolling(60).std() * np.sqrt(252)
    feat["vol_10d_ann"] = vol10
    feat["vol_20d_ann"] = vol20
    feat["vol_ratio_10_60"] = vol10 / vol60.replace(0, np.nan)
    bb_std = gold.rolling(20).std()
    feat["bb_zscore_20d"] = (gold - gold.rolling(20).mean()) / bb_std.replace(0, np.nan)

    # 3. Macro & Cross-Asset Signals
    dxy_ret1 = np.log(df["dxy"] / df["dxy"].shift(1))
    sp_ret1 = np.log(df["sp500"] / df["sp500"].shift(1))
    oil_ret1 = np.log(df["oil_wti"].clip(lower=1.0) / df["oil_wti"].clip(lower=1.0).shift(1))
    us10y_diff5 = df["us10y"].diff(5)
    us10y_diff20 = df["us10y"].diff(20)

    feat["dxy_ret_5d"] = np.log(df["dxy"] / df["dxy"].shift(5))
    feat["dxy_ret_20d"] = np.log(df["dxy"] / df["dxy"].shift(20))
    feat["us10y_level"] = df["us10y"]
    feat["us10y_chg_5d"] = us10y_diff5
    feat["us10y_chg_20d"] = us10y_diff20
    feat["sp500_ret_5d"] = np.log(df["sp500"] / df["sp500"].shift(5))
    feat["sp500_ret_20d"] = np.log(df["sp500"] / df["sp500"].shift(20))
    feat["oil_ret_5d"] = np.log(df["oil_wti"].clip(lower=1.0) / df["oil_wti"].clip(lower=1.0).shift(5))
    feat["usdvnd_ret_20d"] = np.log(df["usdvnd"] / df["usdvnd"].shift(20))

    # Rolling Cross-Asset Correlations (20D)
    feat["corr_gold_dxy_20d"] = ret1.rolling(20).corr(dxy_ret1)
    feat["corr_gold_sp500_20d"] = ret1.rolling(20).corr(sp_ret1)
    feat["corr_gold_oil_20d"] = ret1.rolling(20).corr(oil_ret1)

    # Calendar / Seasonality
    feat["month_sin"] = np.sin(2 * np.pi * df.index.month / 12.0)
    feat["month_cos"] = np.cos(2 * np.pi * df.index.month / 12.0)

    # Attach reference price columns for reporting (NOT used as raw ML features)
    feat["gold_usd"] = df["gold_usd"]
    feat["gold_vnd_tael_m"] = df["gold_vnd_tael_m"]
    feat["dxy"] = df["dxy"]
    feat["us10y"] = df["us10y"]
    feat["usdvnd"] = df["usdvnd"]

    # Targets: 5-day forward return & direction (NaN for the most recent 5 rows -> live inference set!)
    feat["target_ret_5d"] = np.log(gold.shift(-HORIZON) / gold)
    feat["target_up_5d"] = (feat["target_ret_5d"] > 0).astype(float)
    feat.loc[feat["target_ret_5d"].isna(), "target_up_5d"] = np.nan

    # Drop warm-up rows (first 200 days for SMA200)
    feature_cols = [c for c in feat.columns if c not in ["gold_usd", "gold_vnd_tael_m", "dxy", "us10y", "usdvnd", "target_ret_5d", "target_up_5d"]]
    feat = feat.dropna(subset=feature_cols).copy()

    out_path = os.path.join(PROC_DIR, "features.csv")
    feat.index.name = "date"
    feat.to_csv(out_path)
    print(f"[02] Engineered {len(feature_cols)} features across {len(feat)} trading days -> {out_path}")
    return feat


if __name__ == "__main__":
    run()
