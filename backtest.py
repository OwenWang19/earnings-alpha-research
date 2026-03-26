import pandas as pd
import numpy as np
from scipy import stats


def compute_ic(factor: pd.DataFrame,
               returns: pd.DataFrame,
               forward_days: int = 5) -> pd.Series:
    """Spearman IC between factor signal and forward returns."""
    fwd_ret   = returns.shift(-forward_days).rolling(forward_days).sum()
    ic_series = []
    dates     = []

    for date in factor.index:
        if date not in fwd_ret.index:
            continue
        f      = factor.loc[date].dropna()
        r      = fwd_ret.loc[date].dropna()
        common = f.index.intersection(r.index)
        if len(common) < 10:
            continue
        ic, _ = stats.spearmanr(f[common], r[common])
        ic_series.append(ic)
        dates.append(date)

    return pd.Series(ic_series, index=dates, name="IC")


def compute_ic_stats(ic: pd.Series) -> dict:
    return {
        "IC_mean":     ic.mean(),
        "IC_std":      ic.std(),
        "ICIR":        ic.mean() / (ic.std() + 1e-9),
        "IC_positive": (ic > 0).mean(),
        "IC_t_stat":   ic.mean() / (ic.std() / np.sqrt(len(ic)) + 1e-9),
    }


def quintile_backtest(factor: pd.DataFrame,
                       returns: pd.DataFrame,
                       n_quantiles: int = 5,
                       forward_days: int = 5,
                       cost_bps: float = 10.0) -> dict:
    """Cross-sectional quintile backtest."""
    fwd_ret  = returns.shift(-forward_days).rolling(forward_days).sum()
    cost     = cost_bps / 10000
    ls_rets  = []
    q_rets   = {f"Q{i+1}": [] for i in range(n_quantiles)}
    dates    = []

    for date in factor.index[252:]:
        if date not in fwd_ret.index:
            continue
        f      = factor.loc[date].dropna()
        r      = fwd_ret.loc[date].dropna()
        common = f.index.intersection(r.index)
        if len(common) < n_quantiles * 3:
            continue

        labels = pd.qcut(f[common], n_quantiles,
                         labels=[f"Q{i+1}" for i in range(n_quantiles)],
                         duplicates="drop")

        for q in [f"Q{i+1}" for i in range(n_quantiles)]:
            mask = labels == q
            q_rets[q].append(r[common][mask].mean() if mask.sum() > 0 else 0.0)

        q5 = r[common][labels == f"Q{n_quantiles}"].mean() if (labels == f"Q{n_quantiles}").sum() > 0 else 0
        q1 = r[common][labels == "Q1"].mean() if (labels == "Q1").sum() > 0 else 0
        ls_rets.append(q5 - q1 - cost)
        dates.append(date)

    ls = pd.Series(ls_rets, index=dates)
    qs = {q: pd.Series(v, index=dates) for q, v in q_rets.items() if len(v) == len(dates)}
    return {"ls": ls, "quantiles": qs}


def compute_metrics(returns: pd.Series, periods_per_year: int = 252) -> dict:
    ann_ret  = returns.mean() * periods_per_year
    ann_vol  = returns.std()  * np.sqrt(periods_per_year)
    sharpe   = ann_ret / (ann_vol + 1e-9)
    cum      = (1 + returns).cumprod()
    max_dd   = ((cum - cum.cummax()) / (cum.cummax() + 1e-9)).min()
    return {
        "ann_return":   ann_ret,
        "ann_vol":      ann_vol,
        "sharpe":       sharpe,
        "max_drawdown": max_dd,
        "hit_rate":     (returns > 0).mean(),
        "total_return": cum.iloc[-1] - 1,
    }


def run_backtest(signals: dict, returns: pd.DataFrame,
                  forward_days: int = 5) -> tuple:
    """Run IC + quintile backtest for all signals."""
    results    = {}
    ic_summary = {}

    print(f"\nBacktesting {len(signals)} signals | {forward_days}-day forward returns")

    for name, signal in signals.items():
        ic      = compute_ic(signal, returns, forward_days)
        ic_stat = compute_ic_stats(ic)
        bt      = quintile_backtest(signal, returns, forward_days=forward_days)
        metrics = compute_metrics(bt["ls"])

        results[name] = {
            "ic": ic, "ic_stats": ic_stat,
            "ls_returns": bt["ls"],
            "quantiles":  bt["quantiles"],
            "metrics":    metrics,
        }
        ic_summary[name] = ic_stat

        print(f"  {name:25s} IC={ic_stat['IC_mean']:.4f} | "
              f"ICIR={ic_stat['ICIR']:.3f} | "
              f"t={ic_stat['IC_t_stat']:.2f} | "
              f"Sharpe={metrics['sharpe']:.3f}")

    ic_df = pd.DataFrame(ic_summary).T
    return results, ic_df


def build_ic_weighted_composite(signals: dict, returns: pd.DataFrame,
                                  ic_threshold: float = 0.005) -> pd.DataFrame:
    """IC-weighted composite of significant signals."""
    from signals import cross_sectional_rank

    ic_weights = {}
    for name, signal in signals.items():
        ic = compute_ic(signal, returns, forward_days=5)
        ic_weights[name] = ic.mean()

    good = {k: v for k, v in signals.items() if ic_weights[k] > ic_threshold}
    if not good:
        good = signals  # fallback

    total_w   = sum(ic_weights[k] for k in good)
    composite = None

    for name, signal in good.items():
        w = ic_weights[name] / (total_w + 1e-9)
        composite = signal * w if composite is None else composite.add(signal * w, fill_value=0)

    return cross_sectional_rank(composite)
