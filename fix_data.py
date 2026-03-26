import yfinance as yf
import pandas as pd
import numpy as np
import os

UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "TSLA", "AMD", "JPM",
    "BAC", "GS", "V", "MA", "JNJ", "UNH", "PFE", "LLY", "XOM", "CVX",
    "WMT", "HD", "MCD", "NKE", "COST"
]

os.makedirs("data", exist_ok=True)
records = []

print("Fetching real earnings data...")
for i, ticker in enumerate(UNIVERSE):
    try:
        t   = yf.Ticker(ticker)
        cal = t.earnings_dates
        if cal is None or len(cal) == 0:
            continue
        cal = cal.reset_index()
        cal.columns = [c.lower().replace(" ","_") for c in cal.columns]
        cal["ticker"] = ticker

        # Rename columns
        col_map = {}
        for c in cal.columns:
            if "eps" in c and "estimate" in c: col_map[c] = "eps_estimate"
            elif "eps" in c and "report" in c: col_map[c] = "eps_reported"
            elif "surprise" in c and "%" in c: col_map[c] = "surprise_pct"
            elif "date" in c or c == "earnings_dates": col_map[c] = "earnings_date"
        cal = cal.rename(columns=col_map)

        if "eps_estimate" in cal.columns and "eps_reported" in cal.columns:
            cal = cal.dropna(subset=["eps_estimate", "eps_reported"])
            cal["surprise_pct"] = ((cal["eps_reported"] - cal["eps_estimate"])
                                    / cal["eps_estimate"].abs().clip(0.01)) * 100
            cal["surprise_pct"] = cal["surprise_pct"].clip(-50, 50)
            records.append(cal[["ticker", "earnings_date", "eps_estimate",
                                  "eps_reported", "surprise_pct"]])
            print(f"  {ticker}: {len(cal)} quarters fetched")
    except Exception as e:
        print(f"  {ticker}: failed ({e})")
        continue

if records:
    df = pd.concat(records, ignore_index=True)
    df["earnings_date"] = pd.to_datetime(df["earnings_date"], utc=True).dt.tz_localize(None)
    df = df.dropna(subset=["surprise_pct"])
    df.to_parquet("data/earnings.parquet")
    print(f"\nSaved {len(df)} real earnings records")
    print(f"Avg surprise: {df['surprise_pct'].mean():.2f}%")
    print(f"Surprise std: {df['surprise_pct'].std():.2f}%")
else:
    print("No real data fetched")
