"""
AI Incidents Event Study — Main Analysis
=========================================
Orchestrates:
  1. Load AI incident database
  2. Fetch / synthesise stock data for each event
  3. Run market-model event study per incident
  4. Aggregate cross-sectional results
  5. Produce tables and charts in /output

Usage
-----
    python src/analysis.py                  # synthetic data (offline)
    python src/analysis.py --real-data      # attempt yfinance download

Results are written to:
    output/event_study_results.csv      — per-event table
    output/aggregate_results.txt        — summary statistics
    output/plots/                       — all figures
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats

# Make src/ importable when run from repo root
SRC = Path(__file__).parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

from ai_incidents_db import load_incidents, get_unique_tickers
from stock_data import (
    get_prices,
    compute_returns,
    MARKET_TICKER,
)
from event_study import (
    run_event,
    aggregate_events,
    CAR_WINDOWS,
)

OUTPUT_DIR = ROOT / "output"
PLOT_DIR = OUTPUT_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# Colour palette (accessible)
COLORS = {
    "neutral":    "#4C72B0",
    "negative":   "#C44E52",
    "positive":   "#55A868",
    "highlight":  "#DD8452",
    "light_grey": "#CCCCCC",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def stars(p: float) -> str:
    if np.isnan(p):
        return ""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def pct(x: float, decimals: int = 2) -> str:
    if np.isnan(x):
        return "—"
    return f"{x*100:.{decimals}f}%"


# ── Data preparation ──────────────────────────────────────────────────────────

def build_event_dataset(
    incidents: pd.DataFrame,
    force_synthetic: bool = True,
) -> pd.DataFrame:
    """
    For each incident fetch a full price history covering:
      estimation window  [-252, -21]
      event window       [-10, +20]
    Returns DataFrame with all needed return series stored as lists.
    """
    EST_WINDOW = (-252, -21)
    EVT_WINDOW = (-10, 20)

    # Determine global date range needed across all incidents
    min_date = incidents["date"].min() + pd.tseries.offsets.BDay(EST_WINDOW[0] - 10)
    max_date = incidents["date"].max() + pd.tseries.offsets.BDay(EVT_WINDOW[1] + 10)

    tickers = get_unique_tickers(incidents)
    prices = get_prices(tickers, min_date, max_date, force_synthetic=force_synthetic)
    returns = compute_returns(prices)

    return returns, prices


# ── Per-event runner ──────────────────────────────────────────────────────────

def run_all_events(incidents: pd.DataFrame, returns: pd.DataFrame) -> list:
    EST_WINDOW = (-252, -21)
    EVT_WINDOW = (-10, 20)

    results = []
    for _, row in incidents.iterrows():
        tkr = row["ticker"]
        evt_date = row["date"]

        if tkr not in returns.columns:
            print(f"  [skip] {tkr} not in returns columns")
            continue
        if MARKET_TICKER not in returns.columns:
            print(f"  [skip] market proxy {MARKET_TICKER} not in returns")
            continue

        ret_stock = returns[tkr]
        ret_market = returns[MARKET_TICKER]

        # Drop rows where either series has NaN
        combined = pd.concat([ret_stock, ret_market], axis=1).dropna()
        ret_stock = combined[tkr]
        ret_market = combined[MARKET_TICKER]

        res = run_event(
            ret_stock=ret_stock,
            ret_market=ret_market,
            event_date=evt_date,
            ticker=tkr,
            incident_type=row.get("incident_type", ""),
            description=row.get("description", ""),
            est_window=EST_WINDOW,
            evt_window=EVT_WINDOW,
        )
        results.append(res)
        status = f"AR(0)={pct(res.ar0):>8s}  CAR[-1,+1]={pct(res.car.get('[-1,+1]', np.nan)):>8s}"
        print(f"  {tkr:5s}  {str(evt_date.date())}  {status}")

    return results


# ── Output tables ─────────────────────────────────────────────────────────────

def print_aggregate_table(agg) -> str:
    lines = []
    sep = "─" * 72
    lines.append(sep)
    lines.append("  AI INCIDENT EVENT STUDY — AGGREGATE RESULTS")
    lines.append(f"  N events (with valid estimates): {agg.n_events}")
    lines.append(sep)
    lines.append(f"\n  {'Window':<14} {'Mean CAR':>10} {'BMP-t':>8} {'p-value':>8} {'Sig':>4}")
    lines.append("  " + "─" * 48)
    for w in agg.windows:
        mc = pct(agg.mean_car.get(w, np.nan))
        bt = f"{agg.bmp_t.get(w, np.nan):.3f}" if not np.isnan(agg.bmp_t.get(w, np.nan)) else "—"
        bp = f"{agg.bmp_p.get(w, np.nan):.3f}" if not np.isnan(agg.bmp_p.get(w, np.nan)) else "—"
        sig = stars(agg.bmp_p.get(w, np.nan))
        lines.append(f"  {w:<14} {mc:>10} {bt:>8} {bp:>8} {sig:>4}")

    if not agg.by_type.empty:
        lines.append(f"\n  By Incident Type  (window: [-1,+1])")
        lines.append("  " + "─" * 56)
        lines.append(f"  {'Type':<28} {'N':>4} {'Mean CAR':>10} {'t':>7} {'Sig':>4}")
        lines.append("  " + "─" * 56)
        for itype, r in agg.by_type.iterrows():
            sig = stars(r.get("p_value", np.nan))
            mc = pct(r["mean_car"])
            t = f"{r['t_stat']:.2f}" if not np.isnan(r["t_stat"]) else "—"
            lines.append(f"  {itype:<28} {int(r['N']):>4} {mc:>10} {t:>7} {sig:>4}")

    lines.append(sep)
    table_str = "\n".join(lines)
    print(table_str)
    return table_str


# ── Visualisations ─────────────────────────────────────────────────────────────

def plot_ar_profile(agg, save_path: Path) -> None:
    """Average daily AR and CAR from t−10 to t+20."""
    if agg.avg_ar_profile.empty:
        return

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    rel = agg.avg_ar_profile.index.values

    # AR
    ax = axes[0]
    bars_pos = agg.avg_ar_profile >= 0
    ax.bar(rel[bars_pos], agg.avg_ar_profile[bars_pos] * 100,
           color=COLORS["positive"], alpha=0.8, label="Positive AR")
    ax.bar(rel[~bars_pos], agg.avg_ar_profile[~bars_pos] * 100,
           color=COLORS["negative"], alpha=0.8, label="Negative AR")
    ax.axvline(0, color="black", linewidth=1.2, linestyle="--", label="Event day")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel("Avg. Abnormal Return (%)")
    ax.set_title(f"Average Daily Abnormal Returns Around AI Incident (N={agg.n_events})")
    ax.legend(fontsize=9)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f%%"))

    # CAR
    ax2 = axes[1]
    car_pos = agg.avg_car_profile >= 0
    ax2.fill_between(rel, agg.avg_car_profile * 100, 0,
                     where=car_pos, color=COLORS["positive"], alpha=0.4)
    ax2.fill_between(rel, agg.avg_car_profile * 100, 0,
                     where=~car_pos, color=COLORS["negative"], alpha=0.4)
    ax2.plot(rel, agg.avg_car_profile * 100, color=COLORS["neutral"], linewidth=2)
    ax2.axvline(0, color="black", linewidth=1.2, linestyle="--")
    ax2.axhline(0, color="black", linewidth=0.5)
    ax2.set_xlabel("Trading Days Relative to Event")
    ax2.set_ylabel("Avg. CAR (%)")
    ax2.set_title("Cumulative Abnormal Returns (Average)")
    ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f%%"))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path.name}")


def plot_car_by_type(agg, save_path: Path) -> None:
    """Bar chart of mean CAR[-1,+1] by incident type."""
    if agg.by_type.empty:
        return

    df = agg.by_type.copy().reset_index()
    df = df.sort_values("mean_car")
    colors = [COLORS["negative"] if v < 0 else COLORS["positive"] for v in df["mean_car"]]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(df["incident_type"], df["mean_car"] * 100, color=colors, alpha=0.85, edgecolor="white")

    # Add significance stars
    for bar, (_, row) in zip(bars, df.iterrows()):
        sig = stars(row.get("p_value", np.nan))
        x = bar.get_width()
        offset = 0.05 if x >= 0 else -0.05
        ax.text(x + offset, bar.get_y() + bar.get_height() / 2,
                f"  {sig}", va="center", fontsize=11, color="black")

    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Mean CAR [-1,+1] (%)")
    ax.set_title("Mean Cumulative Abnormal Return by AI Incident Type")
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path.name}")


def plot_car_scatter(agg, save_path: Path) -> None:
    """Scatter: CAR[-1,+1] per event, coloured by ticker."""
    df = agg.event_df.dropna(subset=["car_[-1,+1]"]).copy()
    if df.empty:
        return

    tickers = df["ticker"].unique()
    cmap = plt.get_cmap("tab10")
    ticker_color = {t: cmap(i % 10) for i, t in enumerate(sorted(tickers))}

    fig, ax = plt.subplots(figsize=(10, 5))
    for tkr, grp in df.groupby("ticker"):
        ax.scatter(
            grp["event_date"],
            grp["car_[-1,+1]"] * 100,
            label=tkr,
            color=ticker_color[tkr],
            s=60,
            alpha=0.8,
            zorder=3,
        )

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Event Date")
    ax.set_ylabel("CAR [-1,+1] (%)")
    ax.set_title("Per-Event Cumulative Abnormal Return [-1,+1] Around AI Incidents")
    ax.legend(title="Ticker", fontsize=8, ncol=2)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path.name}")


def plot_volatility(agg, save_path: Path) -> None:
    """Box plot of pre vs post-event volatility, and histogram of vol ratios."""
    df = agg.event_df.dropna(subset=["vol_pre", "vol_post"]).copy()
    if df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    # Box plot
    ax = axes[0]
    data = [df["vol_pre"].values * 100, df["vol_post"].values * 100]
    bp = ax.boxplot(data, tick_labels=["Pre-Event\n(−20 to −1)", "Post-Event\n(+1 to +20)"],
                    patch_artist=True, medianprops={"color": "black", "linewidth": 2})
    bp["boxes"][0].set_facecolor(COLORS["neutral"] + "88")
    bp["boxes"][1].set_facecolor(COLORS["highlight"] + "88")
    ax.set_ylabel("Daily Return Std Dev (%)")
    ax.set_title("Return Volatility: Pre vs. Post AI Incident")

    # Histogram of ratio
    ax2 = axes[1]
    ratios = df["vol_ratio"].dropna()
    ax2.hist(ratios, bins=12, color=COLORS["highlight"], alpha=0.75, edgecolor="white")
    ax2.axvline(1.0, color="black", linestyle="--", linewidth=1.2, label="Ratio = 1")
    ax2.axvline(ratios.mean(), color=COLORS["negative"], linestyle="-", linewidth=1.5,
                label=f"Mean = {ratios.mean():.2f}")
    ax2.set_xlabel("Volatility Ratio (Post/Pre)")
    ax2.set_ylabel("Number of Events")
    ax2.set_title("Distribution of Post/Pre Volatility Ratios")
    ax2.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path.name}")


def plot_individual_events(results, save_dir: Path, max_plots: int = 6) -> None:
    """Plot CAR path for up to *max_plots* noteworthy events."""
    valid = [r for r in results if len(r.ar) > 0 and not np.isnan(r.alpha)]
    # Prioritise largest absolute CAR
    valid_sorted = sorted(
        valid,
        key=lambda r: abs(r.car.get("[-1,+1]", 0) or 0),
        reverse=True,
    )[:max_plots]

    n = len(valid_sorted)
    if n == 0:
        return
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 4 * rows), squeeze=False)
    axes_flat = [axes[r][c] for r in range(rows) for c in range(cols)]

    for i, res in enumerate(valid_sorted):
        ax = axes_flat[i]
        rel = np.arange(-10, -10 + len(res.ar))
        car = np.cumsum(res.ar.values)

        col = COLORS["negative"] if car[-1] < 0 else COLORS["positive"]
        ax.plot(rel, car * 100, color=col, linewidth=2)
        ax.fill_between(rel, car * 100, 0,
                        where=(car >= 0), color=COLORS["positive"], alpha=0.25)
        ax.fill_between(rel, car * 100, 0,
                        where=(car < 0), color=COLORS["negative"], alpha=0.25)
        ax.axvline(0, color="black", linestyle="--", linewidth=1)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_title(
            f"{res.ticker}  {res.event_date.date()}\n{res.incident_type}",
            fontsize=8,
        )
        ax.set_xlabel("Days", fontsize=8)
        ax.set_ylabel("CAR (%)", fontsize=8)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
        ax.tick_params(labelsize=7)

    # Hide unused subplots
    for j in range(n, rows * cols):
        axes_flat[j].set_visible(False)

    fig.suptitle("Individual Event CAR Paths (Top Events by |CAR[-1,+1]|)", fontsize=11)
    plt.tight_layout()
    save_path = save_dir / "individual_events_car.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path.name}")


def plot_beta_histogram(agg, save_path: Path) -> None:
    """Distribution of estimated betas across events."""
    df = agg.event_df.dropna(subset=["beta"])
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df["beta"], bins=12, color=COLORS["neutral"], alpha=0.8, edgecolor="white")
    ax.axvline(df["beta"].mean(), color=COLORS["negative"], linestyle="--", linewidth=1.5,
               label=f"Mean β = {df['beta'].mean():.2f}")
    ax.axvline(1.0, color="black", linestyle=":", linewidth=1, label="β = 1")
    ax.set_xlabel("Estimated Market Beta")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of Market Betas (Estimation Window)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path.name}")


def plot_heatmap_car_by_ticker_type(agg, save_path: Path) -> None:
    """Heatmap: mean CAR[-1,+1] by (ticker, incident_type)."""
    df = agg.event_df.dropna(subset=["car_[-1,+1]"]).copy()
    if df.empty:
        return
    pivot = df.pivot_table(
        values="car_[-1,+1]",
        index="ticker",
        columns="incident_type",
        aggfunc="mean",
    )
    if pivot.empty:
        return
    fig, ax = plt.subplots(figsize=(max(8, pivot.shape[1] * 1.5), max(4, pivot.shape[0] * 0.7)))
    im = ax.imshow(pivot.values * 100, aspect="auto", cmap="RdYlGn", vmin=-5, vmax=5)
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_xticklabels(pivot.columns, rotation=40, ha="right", fontsize=9)
    ax.set_yticks(range(pivot.shape[0]))
    ax.set_yticklabels(pivot.index, fontsize=9)
    # Annotate cells
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val*100:.1f}%", ha="center", va="center", fontsize=8)
    plt.colorbar(im, ax=ax, label="Mean CAR [-1,+1] (%)")
    ax.set_title("Mean CAR [-1,+1] by Ticker × Incident Type")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path.name}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main(force_synthetic: bool = True) -> None:
    print("=" * 72)
    print("  AI INCIDENTS × STOCK MARKET — EVENT STUDY")
    print("=" * 72)

    # 1. Load incidents
    print("\n[1] Loading AI incident database...")
    incidents = load_incidents()
    print(f"    {len(incidents)} incidents across {incidents['ticker'].nunique()} tickers")
    print(incidents[["date", "ticker", "incident_type"]].to_string(index=False))

    # 2. Fetch prices / returns
    print("\n[2] Fetching price data...")
    returns, prices = build_event_dataset(incidents, force_synthetic=force_synthetic)
    print(f"    Returns shape: {returns.shape}  ({returns.index[0].date()} → {returns.index[-1].date()})")

    # 3. Run event study
    print("\n[3] Running event study for each incident...")
    results = run_all_events(incidents, returns)
    valid_results = [r for r in results if not np.isnan(r.alpha)]
    print(f"\n    Valid estimates: {len(valid_results)} / {len(results)}")

    # 4. Aggregate
    print("\n[4] Aggregating cross-sectional results...")
    agg = aggregate_events(valid_results)

    # 5. Print summary
    print("\n[5] Summary statistics:")
    table_str = print_aggregate_table(agg)
    with open(OUTPUT_DIR / "aggregate_results.txt", "w") as f:
        f.write(table_str)
    print(f"    Saved: aggregate_results.txt")

    # 6. Save per-event CSV
    if not agg.event_df.empty:
        out_csv = OUTPUT_DIR / "event_study_results.csv"
        agg.event_df.to_csv(out_csv, index=False, float_format="%.6f")
        print(f"    Saved: event_study_results.csv")

    # 7. Visualisations
    print("\n[6] Generating plots...")
    plot_ar_profile(agg,          PLOT_DIR / "ar_car_profile.png")
    plot_car_by_type(agg,         PLOT_DIR / "car_by_incident_type.png")
    plot_car_scatter(agg,         PLOT_DIR / "car_scatter_by_event.png")
    plot_volatility(agg,          PLOT_DIR / "volatility_analysis.png")
    plot_individual_events(results, PLOT_DIR)
    plot_beta_histogram(agg,      PLOT_DIR / "beta_distribution.png")
    plot_heatmap_car_by_ticker_type(agg, PLOT_DIR / "car_heatmap.png")

    print("\n[7] Done. Outputs in:", OUTPUT_DIR)
    print("=" * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Incidents Event Study")
    parser.add_argument(
        "--real-data",
        action="store_true",
        help="Attempt to download real stock data via yfinance (requires internet)",
    )
    args = parser.parse_args()
    main(force_synthetic=not args.real_data)
