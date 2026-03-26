import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os

from data_pipeline import fetch_price_data, fetch_earnings_data, build_surprise_panel
from signals import build_earnings_alpha
from backtest import run_backtest, build_ic_weighted_composite, compute_ic, compute_ic_stats, quintile_backtest, compute_metrics

np.random.seed(42)
os.makedirs("output", exist_ok=True)

START        = "2020-01-01"
END          = "2024-12-31"
FORWARD_DAYS = 5

# ── STEP 1: LOAD DATA ─────────────────────────
print("=" * 55)
print("Step 1: Load Price & Earnings Data")
print("=" * 55)

data     = fetch_price_data(start=START, end=END)
close    = data["close"]
returns  = data["returns"]

earnings = fetch_earnings_data(list(close.columns))
panel    = build_surprise_panel(earnings, close.index)
panel    = panel.reindex(columns=close.columns)

print(f"\nEarnings panel: {panel.shape[1]} stocks | {panel.shape[0]} days")
print(f"Avg surprise:   {panel.mean().mean()*100:.2f}%")
print(f"Surprise std:   {panel.std().mean()*100:.2f}%")

# ── STEP 2: BUILD SIGNALS ─────────────────────
print("\n" + "=" * 55)
print("Step 2: Build Earnings Alpha Signals")
print("=" * 55)

signals = build_earnings_alpha(panel, returns)

# ── STEP 3: BACKTEST ──────────────────────────
print("\n" + "=" * 55)
print("Step 3: IC Analysis + Quintile Backtest")
print("=" * 55)

results, ic_df = run_backtest(signals, returns, FORWARD_DAYS)

# ── STEP 4: IC-WEIGHTED COMPOSITE ────────────
print("\n" + "=" * 55)
print("Step 4: IC-Weighted Composite Signal")
print("=" * 55)

composite = build_ic_weighted_composite(signals, returns)
ic_comp   = compute_ic(composite, returns, FORWARD_DAYS)
ic_stat   = compute_ic_stats(ic_comp)
bt_comp   = quintile_backtest(composite, returns, forward_days=FORWARD_DAYS)
metrics   = compute_metrics(bt_comp["ls"])

print(f"\nComposite Alpha:")
print(f"  IC Mean:      {ic_stat['IC_mean']:.4f}")
print(f"  ICIR:         {ic_stat['ICIR']:.3f}")
print(f"  IC t-stat:    {ic_stat['IC_t_stat']:.2f}")
print(f"  Sharpe:       {metrics['sharpe']:.3f}")
print(f"  Ann. Return:  {metrics['ann_return']*100:.1f}%")
print(f"  Max Drawdown: {metrics['max_drawdown']*100:.1f}%")
print(f"  Hit Rate:     {metrics['hit_rate']*100:.1f}%")

ic_df.to_csv("output/earnings_ic_summary.csv")

# ── STEP 5: PLOTS ─────────────────────────────
print("\n" + "=" * 55)
print("Step 5: Generate Plots")
print("=" * 55)

fig = plt.figure(figsize=(18, 14))
gs  = gridspec.GridSpec(3, 2, hspace=0.45, wspace=0.35)

# Plot 1: Cumulative L/S returns all signals
ax1 = fig.add_subplot(gs[0, :])
colors = plt.cm.tab10(np.linspace(0, 1, len(results) + 1))
for (name, res), color in zip(results.items(), colors):
    cum = (1 + res["ls_returns"]).cumprod() - 1
    ax1.plot(cum.index, cum * 100, lw=1.2, label=name, color=color, alpha=0.8)
cum_comp = (1 + bt_comp["ls"]).cumprod() - 1
ax1.plot(cum_comp.index, cum_comp * 100, lw=2.5,
         label=f"Composite (Sharpe={metrics['sharpe']:.2f})",
         color="black", ls="--")
ax1.axhline(0, color="gray", lw=0.8, ls="--")
ax1.set_title("Cumulative Long-Short Returns — Earnings Alpha Signals", fontsize=12)
ax1.set_ylabel("Return (%)")
ax1.legend(fontsize=7, ncol=3, loc="upper left")
ax1.grid(alpha=0.2)

# Plot 2: IC over time (composite)
ax2 = fig.add_subplot(gs[1, 0])
ax2.bar(ic_comp.index, ic_comp.values,
        color=["green" if x > 0 else "red" for x in ic_comp.values],
        alpha=0.5, width=1)
ax2.plot(ic_comp.rolling(63).mean().index,
         ic_comp.rolling(63).mean().values,
         color="black", lw=1.5, label="63-day rolling IC")
ax2.axhline(0, color="black", lw=0.8)
ax2.set_title(f"Composite IC over Time (ICIR={ic_stat['ICIR']:.3f})")
ax2.set_ylabel("IC")
ax2.legend(fontsize=8)
ax2.grid(alpha=0.2)

# Plot 3: Quintile returns
ax3 = fig.add_subplot(gs[1, 1])
q_means  = {q: v.mean() * 252 * 100 for q, v in bt_comp["quantiles"].items()}
colors_q = ["#d32f2f", "#ef9a9a", "#e0e0e0", "#a5d6a7", "#2e7d32"]
bars = ax3.bar(q_means.keys(), q_means.values(),
               color=colors_q[:len(q_means)], alpha=0.8, edgecolor="black")
ax3.axhline(0, color="black", lw=0.8)
ax3.set_title("Annualised Return by Quintile (Composite)")
ax3.set_ylabel("Ann. Return (%)")
for bar, val in zip(bars, q_means.values()):
    ax3.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + (0.3 if val >= 0 else -1.5),
             f"{val:.1f}%", ha="center", fontsize=9)
ax3.grid(alpha=0.2, axis="y")

# Plot 4: IC comparison
ax4 = fig.add_subplot(gs[2, 0])
ic_means  = ic_df["IC_mean"].sort_values(ascending=True)
bar_colors = ["green" if x > 0 else "red" for x in ic_means.values]
ax4.barh(ic_means.index, ic_means.values, color=bar_colors, alpha=0.7)
ax4.axvline(0,    color="black",  lw=0.8)
ax4.axvline(0.01, color="orange", lw=1, ls="--", label="IC=0.01 threshold")
ax4.set_title("IC Mean by Signal")
ax4.set_xlabel("IC Mean")
ax4.legend(fontsize=8)
ax4.grid(alpha=0.2, axis="x")

# Plot 5: Surprise distribution
ax5 = fig.add_subplot(gs[2, 1])
latest_surprise = panel.iloc[-1].dropna()
ax5.hist(latest_surprise * 100, bins=30, color="steelblue", alpha=0.7, edgecolor="black")
ax5.axvline(0, color="black", lw=1, ls="--")
ax5.axvline(latest_surprise.mean() * 100, color="red", lw=1.5,
            label=f"Mean = {latest_surprise.mean()*100:.1f}%")
ax5.set_title("Earnings Surprise Distribution (Latest Quarter)")
ax5.set_xlabel("Surprise (%)")
ax5.set_ylabel("Count")
ax5.legend(fontsize=8)
ax5.grid(alpha=0.2)

plt.suptitle("Earnings Surprise Alpha Research — S&P 500 Universe (2020-2024)",
             fontsize=13, fontweight="bold")
fig.savefig("output/earnings_alpha.png", dpi=150, bbox_inches="tight")
plt.close()

print("  -> Saved: output/earnings_alpha.png")
print("  -> Saved: output/earnings_ic_summary.csv")
print("\nDone!")
