import yfinance as yf
import pandas as pd
import numpy as np
import os

# S&P 500 universe - same as equity alpha project
UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "TSLA", "AMD", "INTC", "CRM",
    "JPM", "BAC", "GS", "MS", "BLK", "V", "MA", "AXP", "WFC", "C",
    "JNJ", "UNH", "PFE", "MRK", "ABBV", "LLY", "TMO", "ABT", "DHR", "BMY",
    "XOM", "CVX", "COP", "SLB", "EOG", "MPC", "VLO", "PSX", "OXY",
    "WMT", "HD", "MCD", "NKE", "SBUX", "TGT", "COST", "LOW", "TJX", "DG",
]


def fetch_price_data(tickers=None, start="2020-01-01", end="2024-12-31"):
    """Fetch adjusted close prices from Yahoo Finance."""
    if tickers is None:
        tickers = UNIVERSE

    os.makedirs("data", exist_ok=True)
    cache = f"data/prices_{start[:4]}_{end[:4]}.parquet"

    if os.path.exists(cache):
        print(f"Loading prices from cache: {cache}")
        close = pd.read_parquet(cache)
    else:
        print(f"Fetching {len(tickers)} stocks...")
        raw   = yf.download(tickers, start=start, end=end,
                            auto_adjust=True, progress=True)
        close = raw["Close"].dropna(how="all", axis=1)
        close.to_parquet(cache)

    close   = close.dropna(thresh=int(len(close) * 0.9), axis=1).ffill().dropna()
    log_ret = np.log(close / close.shift(1)).dropna()
    print(f"Prices loaded: {close.shape[1]} stocks | {close.shape[0]} days")
    return {"close": close, "returns": log_ret}


def fetch_earnings_data(tickers=None):
    """
    Fetch quarterly earnings data from Yahoo Finance.

    For each stock, retrieves:
        - Reported EPS
        - Estimated EPS (analyst consensus)
        - Earnings Surprise = (Reported - Estimated) / |Estimated|
        - Surprise % 
    """
    if tickers is None:
        tickers = UNIVERSE

    os.makedirs("data", exist_ok=True)
    cache = "data/earnings.parquet"

    if os.path.exists(cache):
        print(f"Loading earnings from cache: {cache}")
        return pd.read_parquet(cache)

    print(f"Fetching earnings data for {len(tickers)} stocks...")

    all_earnings = []

    for i, ticker in enumerate(tickers):
        try:
            stock = yf.Ticker(ticker)
            cal   = stock.earnings_dates

            if cal is None or len(cal) == 0:
                continue

            cal = cal.reset_index()
            cal.columns = [c.lower().replace(" ", "_") for c in cal.columns]

            # Keep relevant columns
            keep = [c for c in cal.columns if any(x in c for x in
                    ["date", "eps", "surprise", "estimate", "reported"])]
            cal  = cal[keep].copy()
            cal["ticker"] = ticker
            all_earnings.append(cal)

            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{len(tickers)} done...")

        except Exception as e:
            continue

    if not all_earnings:
        print("Warning: No earnings data fetched, generating synthetic data")
        return _generate_synthetic_earnings(tickers)

    df = pd.concat(all_earnings, ignore_index=True)

    # Standardise date column
    date_col = [c for c in df.columns if "date" in c]
    if date_col:
        df = df.rename(columns={date_col[0]: "earnings_date"})
        df["earnings_date"] = pd.to_datetime(df["earnings_date"], utc=True).dt.tz_localize(None)

    df.to_parquet(cache)
    print(f"Earnings data saved: {len(df)} records")
    return df


def _generate_synthetic_earnings(tickers, start="2020-01-01", end="2024-12-31",
                                   n_quarters=20):
    """
    Generate synthetic earnings surprise data for backtesting.

    Simulates quarterly earnings with:
    - Surprise drawn from N(0, 0.05) — mean zero, 5% std
    - Persistent surprise: some stocks systematically beat/miss
    - Surprise autocorrelation: SUE drift effect
    """
    np.random.seed(42)
    records = []

    # Generate quarterly dates
    quarters = pd.date_range(start=start, end=end, freq="QE")

    for ticker in tickers:
        # Each stock has a persistent "surprise tendency"
        bias = np.random.normal(0, 0.02)

        prev_surprise = 0
        for q_date in quarters:
            # SUE (Standardised Unexpected Earnings) with persistence
            surprise = bias + 0.3 * prev_surprise + np.random.normal(0, 0.04)
            surprise = np.clip(surprise, -0.5, 0.5)

            est_eps      = abs(np.random.normal(2.0, 0.5))
            reported_eps = est_eps * (1 + surprise)

            records.append({
                "ticker":        ticker,
                "earnings_date": q_date,
                "eps_estimate":  est_eps,
                "eps_reported":  reported_eps,
                "surprise_pct":  surprise * 100,
                "surprise":      surprise,
            })
            prev_surprise = surprise

    df = pd.DataFrame(records)
    print(f"Generated synthetic earnings: {len(df)} records for {len(tickers)} stocks")
    return df


def build_surprise_panel(earnings_df: pd.DataFrame,
                          price_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Convert earnings records into a daily panel of surprise signals.

    For each trading day, the signal = most recent earnings surprise
    (carried forward until the next earnings date).

    Returns:
        DataFrame (n_days x n_stocks) with surprise values
    """
    tickers = earnings_df["ticker"].unique()
    panel   = pd.DataFrame(index=price_dates, columns=tickers, dtype=float)

    for ticker in tickers:
        df_t = earnings_df[earnings_df["ticker"] == ticker].copy()

        if "earnings_date" not in df_t.columns:
            continue

        df_t = df_t.dropna(subset=["earnings_date"])
        df_t = df_t.sort_values("earnings_date")

        # Use surprise_pct if available, else compute from eps columns
        if "surprise_pct" in df_t.columns:
            surprise_col = "surprise_pct"
        elif "eps_estimate" in df_t.columns and "eps_reported" in df_t.columns:
            df_t["surprise_pct"] = ((df_t["eps_reported"] - df_t["eps_estimate"])
                                     / (df_t["eps_estimate"].abs() + 1e-9) * 100)
            surprise_col = "surprise_pct"
        else:
            continue

        # Forward fill surprise to daily frequency
        surprise_series = df_t.set_index("earnings_date")[surprise_col]
        surprise_series = surprise_series[~surprise_series.index.duplicated()]
        surprise_series = surprise_series.reindex(price_dates, method="ffill")
        panel[ticker]   = surprise_series

    return panel.astype(float)