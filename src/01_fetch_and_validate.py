"""
Step 01: Automated Daily Market Data Ingestion & Data Quality Validation.

Fetches 6+ years of daily market data from Yahoo Finance:
- Gold Futures (GC=F) [USD / troy oz]
- US Dollar Index (DX-Y.NYB)
- US 10-Year Treasury Yield (^TNX)
- S&P 500 Index (^GSPC)
- WTI Crude Oil Futures (CL=F)
- USD/VND Exchange Rate (VND=X)

Applies strict data-quality validation rules and saves clean raw data to data/raw/.
"""

import json
import os
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yfinance as yf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)

TICKERS = {
    "gold_usd": "GC=F",
    "dxy": "DX-Y.NYB",
    "us10y": "^TNX",
    "sp500": "^GSPC",
    "oil_wti": "CL=F",
    "usdvnd": "VND=X",
}

TROY_OZ_PER_TAEL = 37.5 / 31.1034768  # 1 lượng (tael) = 37.5g = 1.205653 troy oz


def fetch_series(ticker: str, start: str = "2018-01-01") -> pd.Series:
    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    if df.empty:
        raise RuntimeError(f"Failed to download data for {ticker}")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close.sort_index()


def run() -> pd.DataFrame:
    print("[01] Fetching live daily market data via yfinance...")
    series_map = {}
    for col, ticker in TICKERS.items():
        s = fetch_series(ticker)
        series_map[col] = s
        print(f"  - {col:10s} ({ticker:8s}): {len(s):4d} rows | latest={s.index[-1].date()} | val={s.iloc[-1]:.2f}")

    df = pd.DataFrame(series_map).sort_index()

    # Keep trading days where Gold has a valid price
    df = df.dropna(subset=["gold_usd"]).copy()

    # Forward-fill macro/FX series on minor holiday mismatches (limit 5 business days)
    for col in ["dxy", "us10y", "sp500", "oil_wti", "usdvnd"]:
        df[col] = df[col].ffill(limit=5).bfill(limit=5)

    # Filter out anomalous zero/negative values on price series
    for col in ["gold_usd", "dxy", "sp500", "usdvnd"]:
        df.loc[df[col] <= 0, col] = np.nan
    df = df.ffill().dropna()

    # Compute Vietnam implied international gold price (million VND / tael)
    df["gold_vnd_tael_m"] = (df["gold_usd"] * TROY_OZ_PER_TAEL * df["usdvnd"]) / 1e6

    # Data Quality Validation Report
    dq_checks = {
        "run_timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "row_count": int(len(df)),
        "date_start": str(df.index.min().date()),
        "date_end": str(df.index.max().date()),
        "missing_values_after_clean": int(df.isna().sum().sum()),
        "duplicate_dates": int(df.index.duplicated().sum()),
        "gold_price_positive": bool((df["gold_usd"] > 0).all()),
        "max_abs_daily_gold_return_pct": round(float(df["gold_usd"].pct_change().abs().max() * 100), 2),
        "status": "PASSED",
    }

    assert dq_checks["missing_values_after_clean"] == 0, "Missing values remain!"
    assert dq_checks["duplicate_dates"] == 0, "Duplicate dates found!"
    assert dq_checks["gold_price_positive"], "Non-positive gold prices detected!"

    out_csv = os.path.join(RAW_DIR, "gold_macro_raw.csv")
    df.index.name = "date"
    df.to_csv(out_csv)

    dq_path = os.path.join(RAW_DIR, "data_quality_report.json")
    with open(dq_path, "w", encoding="utf-8") as f:
        json.dump(dq_checks, f, indent=2)

    print(f"[01] Saved {len(df)} validated rows to {out_csv} (latest: {dq_checks['date_end']})")
    return df


if __name__ == "__main__":
    run()
