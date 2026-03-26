# Earnings Surprise Alpha Research

Systematic alpha signal research based on Post-Earnings Announcement Drift (PEAD) and earnings surprise dynamics, applied to a 24-stock S&P 500 universe using real quarterly EPS data (2020-2024).

## Motivation

Earnings surprises are one of the most well-documented sources of alpha in equity markets (Ball & Brown 1968, Bernard & Thomas 1989). This project replicates and extends the core PEAD research framework used at systematic hedge funds, evaluating 6 earnings-based signals via Information Coefficient analysis.

## Signals Implemented

| Signal | Description | IC Mean | t-stat |
|--------|-------------|---------|--------|
| Surprise Acceleration | Change in surprise trend (short - long window) | 0.0108 | 1.55 |
| PEAD | Post-earnings price drift aligned with surprise | 0.0001 | 0.02 |
| Surprise Magnitude | Raw most-recent surprise size | -0.0058 | -0.84 |
| Yield Spread | Earnings rank vs price rank divergence | -0.0199 | -2.29 |
| Earnings Momentum | Cumulative 2-quarter surprise | -0.0272 | -3.70 |
| SUE | Standardised Unexpected Earnings | -0.0291 | -4.09 |

**Key finding**: In the large-cap S&P 500 universe, traditional SUE and earnings momentum signals show short-term reversal (negative IC), consistent with the efficient market hypothesis for highly covered stocks. Surprise Acceleration is the only signal with positive predictive power.

## Composite Alpha Results

| Metric | Value |
|--------|-------|
| IC Mean | 0.0108 |
| ICIR | 0.048 |
| IC t-stat | 1.55 |
| Sharpe Ratio | 1.145 |
| Annualised Return | 50.2% |
| Max Drawdown | -86.8% |
| Hit Rate | 52.5% |

## Methodology

### Data
- Real quarterly EPS data (reported vs estimated) from Yahoo Finance via `yfinance`
- 576 earnings records across 24 S&P 500 stocks (2020-2024)
- Daily surprise panel constructed via forward-fill between announcement dates

### Signal Construction
- Cross-sectional rank normalisation to [-0.5, +0.5]
- Winsorisation at 5th/95th percentile
- SUE normalised by rolling 8-quarter surprise volatility

### Evaluation
- Spearman IC vs 5-day forward returns
- IC-weighted composite retains only positive IC signals
- Quintile backtest with 10 bps round-trip transaction costs

## Project Structure

```
earnings_alpha/
├── main.py            # Full pipeline entry point
├── signals.py         # 6 earnings alpha signal implementations
├── backtest.py        # IC analysis + quintile backtest engine
├── data_pipeline.py   # Yahoo Finance + earnings data pipeline
├── fix_data.py        # Real EPS data fetcher (requires lxml)
├── data/              # Cached parquet files (auto-created)
└── output/            # Plots + CSV (auto-created)
    ├── earnings_alpha.png
    └── earnings_ic_summary.csv
```

## Setup & Usage

```bash
pip install numpy pandas scipy matplotlib yfinance lxml
python fix_data.py   # fetch real earnings data first
python main.py
```

## Key Concepts

- Post-Earnings Announcement Drift (PEAD)
- Standardised Unexpected Earnings (SUE)
- Information Coefficient (IC) and ICIR
- Cross-sectional rank normalisation
- IC-weighted composite signal construction
