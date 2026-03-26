import pandas as pd
import numpy as np


# ─────────────────────────────────────────────
# EARNINGS SURPRISE SIGNALS
# ─────────────────────────────────────────────
# Post-Earnings Announcement Drift (PEAD):
# Stocks with positive earnings surprises continue
# to drift upward for weeks/months after announcement.
# One of the most robust anomalies in finance.
# (Ball & Brown 1968, Bernard & Thomas 1989)
# ─────────────────────────────────────────────

def cross_sectional_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Rank normalise to [-0.5, +0.5] cross-sectionally."""
    return df.rank(axis=1, pct=True) - 0.5


def winsorise(df: pd.DataFrame, pct: float = 0.05) -> pd.DataFrame:
    lo = df.quantile(pct / 2, axis=1)
    hi = df.quantile(1 - pct / 2, axis=1)
    return df.clip(lower=lo, upper=hi, axis=0)


def sue_signal(surprise_panel: pd.DataFrame) -> pd.DataFrame:
    """
    Standardised Unexpected Earnings (SUE) Signal.

    SUE = earnings_surprise / std(surprise over past 8 quarters)
    Normalises surprise by historical volatility of surprises.

    Long: high SUE (consistent positive surprises)
    Short: low SUE (consistent negative surprises)
    """
    # Rolling standardisation of surprise
    sue = surprise_panel / (surprise_panel.rolling(8 * 63, min_periods=4).std() + 1e-9)
    return cross_sectional_rank(winsorise(sue))


def earnings_momentum(surprise_panel: pd.DataFrame,
                       window: int = 126) -> pd.DataFrame:
    """
    Earnings Momentum: Cumulative Surprise over past 2 quarters.

    Stocks with consistently positive surprises tend to keep beating.
    Captures analyst under-reaction to improving fundamentals.
    """
    cum_surprise = surprise_panel.rolling(window).sum()
    return cross_sectional_rank(winsorise(cum_surprise))


def surprise_magnitude(surprise_panel: pd.DataFrame) -> pd.DataFrame:
    """
    Most Recent Surprise Magnitude.

    Large positive surprises have stronger immediate drift.
    Signal decays as new information arrives.
    """
    return cross_sectional_rank(winsorise(surprise_panel))


def surprise_acceleration(surprise_panel: pd.DataFrame,
                            short_w: int = 63,
                            long_w:  int = 126) -> pd.DataFrame:
    """
    Surprise Acceleration: change in surprise trend.

    Acceleration = recent_avg_surprise - longer_avg_surprise
    Positive acceleration: surprises are improving → long
    """
    recent = surprise_panel.rolling(short_w).mean()
    longer = surprise_panel.rolling(long_w).mean()
    accel  = recent - longer
    return cross_sectional_rank(winsorise(accel))


# ─────────────────────────────────────────────
# PRICE-BASED SIGNALS (complement earnings)
# ─────────────────────────────────────────────

def pre_announcement_drift(returns: pd.DataFrame,
                             window: int = 5) -> pd.DataFrame:
    """
    Pre-Announcement Price Drift.

    Stocks tend to drift in the direction of the upcoming
    earnings surprise in the days before announcement
    (informed trading / information leakage).
    """
    cum_ret = returns.rolling(window).sum()
    return cross_sectional_rank(winsorise(cum_ret))


def post_earnings_momentum(returns: pd.DataFrame,
                             surprise_panel: pd.DataFrame,
                             window: int = 21) -> pd.DataFrame:
    """
    Post-Earnings Announcement Drift (PEAD).

    Combines recent returns with surprise direction.
    Strong signal: positive surprise + positive return drift.
    """
    ret_signal      = returns.rolling(window).sum()
    surprise_signal = surprise_panel
    combined        = ret_signal * np.sign(surprise_signal)
    return cross_sectional_rank(winsorise(combined))


def earnings_yield_spread(returns: pd.DataFrame,
                           surprise_panel: pd.DataFrame) -> pd.DataFrame:
    """
    Earnings Yield Spread Signal.

    Measures divergence between price momentum and earnings surprise.
    When earnings beat but price hasn't moved → strong long signal.
    """
    price_mom = returns.rolling(63).sum()
    earn_mom  = surprise_panel.rolling(63).mean()

    # Normalise both to same scale
    p_rank = price_mom.rank(axis=1, pct=True)
    e_rank = earn_mom.rank(axis=1, pct=True)

    # High earnings rank but low price rank = undervalued alpha
    spread = e_rank - p_rank
    return cross_sectional_rank(winsorise(spread))


# ─────────────────────────────────────────────
# COMPOSITE SIGNAL
# ─────────────────────────────────────────────

def build_earnings_alpha(surprise_panel: pd.DataFrame,
                          returns: pd.DataFrame) -> dict:
    """
    Build all earnings-based alpha signals.
    Returns dict of signal DataFrames.
    """
    print("Building earnings alpha signals...")

    signals = {}

    signals["sue"]              = sue_signal(surprise_panel)
    print("  ✓ SUE (Standardised Unexpected Earnings)")

    signals["earnings_momentum"] = earnings_momentum(surprise_panel)
    print("  ✓ Earnings Momentum")

    signals["surprise_magnitude"] = surprise_magnitude(surprise_panel)
    print("  ✓ Surprise Magnitude")

    signals["surprise_accel"]   = surprise_acceleration(surprise_panel)
    print("  ✓ Surprise Acceleration")

    signals["pead"]             = post_earnings_momentum(returns, surprise_panel)
    print("  ✓ PEAD (Post-Earnings Announcement Drift)")

    signals["yield_spread"]     = earnings_yield_spread(returns, surprise_panel)
    print("  ✓ Earnings Yield Spread")

    print(f"  ✓ {len(signals)} signals built")
    return signals
