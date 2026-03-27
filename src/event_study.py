"""
Event Study Engine
==================
Implements the standard market-model event study methodology:

  1. Estimation window  : fit OLS  Ri = α + β·Rm + ε
  2. Event window       : AR_t  = Ri_t − (α̂ + β̂·Rm_t)
  3. CAR                : cumulative sum of AR over sub-windows
  4. Tests              : t-test, Patell Z, BMP cross-sectional t-test
  5. Volatility         : pre/post event variance ratio (Levene + F-test)

References
----------
MacKinlay (1997) JEL; Brown & Warner (1985) JFE;
Boehmer, Musumeci & Poulsen (1991) JFE (BMP test).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats


# ── Data containers ──────────────────────────────────────────────────────────

@dataclass
class EventResult:
    """Single-event estimation output."""
    ticker: str
    event_date: pd.Timestamp
    incident_type: str
    description: str

    # Market model parameters
    alpha: float = np.nan
    beta: float = np.nan
    r_squared: float = np.nan
    resid_std: float = np.nan          # σ_ε from estimation window

    # Abnormal-return series (event window only, index = trading day rel. to 0)
    ar: pd.Series = field(default_factory=pd.Series)
    dates: object = field(default_factory=lambda: pd.DatetimeIndex([]))

    # CAR over selected windows
    car: dict[str, float] = field(default_factory=dict)      # e.g. "[-1,+1]": value
    car_t: dict[str, float] = field(default_factory=dict)    # t-statistics
    car_p: dict[str, float] = field(default_factory=dict)    # p-values

    # AR on event day (t=0)
    ar0: float = np.nan
    ar0_t: float = np.nan
    ar0_p: float = np.nan

    # Volatility
    vol_pre: float = np.nan       # std of returns in pre-event window
    vol_post: float = np.nan      # std of returns in post-event window
    vol_ratio: float = np.nan     # post/pre
    vol_f_p: float = np.nan       # p-value of Levene test


@dataclass
class AggregateResult:
    """Cross-sectional aggregation over all events."""
    n_events: int = 0
    windows: list[str] = field(default_factory=list)

    # Average CARs and BMP test statistics
    mean_car: dict[str, float] = field(default_factory=dict)
    bmp_t: dict[str, float] = field(default_factory=dict)
    bmp_p: dict[str, float] = field(default_factory=dict)

    # By incident type
    by_type: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Full event-level DataFrame
    event_df: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Average abnormal return profile [-10, +20]
    avg_ar_profile: pd.Series = field(default_factory=pd.Series)
    avg_car_profile: pd.Series = field(default_factory=pd.Series)


# ── Core estimation ──────────────────────────────────────────────────────────

CAR_WINDOWS = {
    "[-1,+1]": (-1, 1),
    "[-3,+3]": (-3, 3),
    "[0,+1]":  (0, 1),
    "[0,+5]":  (0, 5),
    "[0,+20]": (0, 20),
    "[-10,+20]": (-10, 20),
}


def estimate_market_model(
    ret_stock: pd.Series,
    ret_market: pd.Series,
    est_slice: slice,
) -> tuple[float, float, float, float]:
    """OLS: Ri = α + β·Rm over estimation window."""
    y = ret_stock.values[est_slice]
    x = ret_market.values[est_slice]
    valid = ~(np.isnan(y) | np.isnan(x))
    y, x = y[valid], x[valid]
    if len(y) < 30:
        return np.nan, np.nan, np.nan, np.nan
    X = np.column_stack([np.ones(len(x)), x])
    coef, res, _, _ = np.linalg.lstsq(X, y, rcond=None)
    alpha, beta = coef
    y_hat = X @ coef
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    sigma = np.sqrt(ss_res / max(len(y) - 2, 1))
    return alpha, beta, r2, sigma


def compute_abnormal_returns(
    ret_stock: pd.Series,
    ret_market: pd.Series,
    alpha: float,
    beta: float,
) -> pd.Series:
    """AR_t = R_stock_t − (α + β·R_market_t)."""
    return ret_stock - (alpha + beta * ret_market)


def car_ttest(ar_evt: pd.Series, sigma: float, t_start: int, t_end: int, rel_idx: np.ndarray) -> tuple[float, float, float]:
    """
    CAR t-test (Brown-Warner parametric).
    σ_CAR = σ_ε · √(window_length)
    """
    mask = (rel_idx >= t_start) & (rel_idx <= t_end)
    if mask.sum() == 0:
        return np.nan, np.nan, np.nan
    car_val = float(ar_evt[mask].sum())
    L = int(mask.sum())
    se = sigma * np.sqrt(L)
    t_stat = car_val / se if se > 0 else np.nan
    p_val = 2 * stats.t.sf(abs(t_stat), df=L - 1) if not np.isnan(t_stat) else np.nan
    return car_val, t_stat, p_val


# ── Single-event wrapper ─────────────────────────────────────────────────────

def run_event(
    ret_stock: pd.Series,
    ret_market: pd.Series,
    event_date: pd.Timestamp,
    ticker: str,
    incident_type: str = "",
    description: str = "",
    est_window: tuple[int, int] = (-252, -21),
    evt_window: tuple[int, int] = (-10, 20),
) -> EventResult:
    """
    Full event study for a single incident.

    *ret_stock* and *ret_market* must be aligned (same DatetimeIndex),
    covering at minimum est_window[0] to evt_window[1] trading days.
    """
    result = EventResult(
        ticker=ticker,
        event_date=event_date,
        incident_type=incident_type,
        description=description,
    )

    dates = ret_stock.index
    if event_date not in dates:
        # Snap to nearest available date
        candidates = dates[dates >= event_date]
        if len(candidates) == 0:
            return result
        event_date = candidates[0]

    t0 = dates.get_loc(event_date)
    n = len(dates)

    # Build relative index (t relative to event day = 0)
    rel = np.arange(len(dates)) - t0

    # Estimation window slice
    est_mask = (rel >= est_window[0]) & (rel <= est_window[1])
    est_sl = np.where(est_mask)[0]
    if len(est_sl) < 30:
        return result
    est_slice = slice(int(est_sl[0]), int(est_sl[-1]) + 1)

    alpha, beta, r2, sigma = estimate_market_model(ret_stock, ret_market, est_slice)
    if np.isnan(alpha):
        return result

    result.alpha = alpha
    result.beta = beta
    result.r_squared = r2
    result.resid_std = sigma

    # Abnormal returns for the whole series
    ar_full = compute_abnormal_returns(ret_stock, ret_market, alpha, beta)

    # Event window
    evt_mask = (rel >= evt_window[0]) & (rel <= evt_window[1])
    ar_evt = ar_full[evt_mask]
    rel_evt = rel[evt_mask]
    result.ar = ar_evt
    result.dates = dates[evt_mask]

    # AR on event day
    t0_mask = rel_evt == 0
    if t0_mask.any():
        ar0 = float(ar_evt[t0_mask].iloc[0])
        t0_stat = ar0 / sigma if sigma > 0 else np.nan
        result.ar0 = ar0
        result.ar0_t = t0_stat
        result.ar0_p = 2 * stats.norm.sf(abs(t0_stat)) if not np.isnan(t0_stat) else np.nan

    # CAR over standard windows
    for label, (ts, te) in CAR_WINDOWS.items():
        car_val, t_stat, p_val = car_ttest(ar_evt, sigma, ts, te, rel_evt)
        result.car[label] = car_val
        result.car_t[label] = t_stat
        result.car_p[label] = p_val

    # Volatility: 20 days pre vs 20 days post
    pre_mask = (rel >= -20) & (rel < 0)
    post_mask = (rel > 0) & (rel <= 20)
    pre_rets = ret_stock[pre_mask].dropna()
    post_rets = ret_stock[post_mask].dropna()
    if len(pre_rets) >= 5 and len(post_rets) >= 5:
        result.vol_pre = float(pre_rets.std())
        result.vol_post = float(post_rets.std())
        result.vol_ratio = result.vol_post / result.vol_pre if result.vol_pre > 0 else np.nan
        _, result.vol_f_p = stats.levene(pre_rets.values, post_rets.values)

    return result


# ── Cross-sectional aggregation ───────────────────────────────────────────────

def bmp_test(sar_values: np.ndarray) -> tuple[float, float]:
    """
    Boehmer-Musumeci-Poulsen (1991) cross-sectional t-test on standardised ARs.
    t_BMP = mean(SAR) / (std(SAR) / √N)
    """
    sar = sar_values[~np.isnan(sar_values)]
    N = len(sar)
    if N < 2:
        return np.nan, np.nan
    t_stat = sar.mean() / (sar.std(ddof=1) / np.sqrt(N))
    p_val = 2 * stats.t.sf(abs(t_stat), df=N - 1)
    return float(t_stat), float(p_val)


def aggregate_events(event_results: list[EventResult]) -> AggregateResult:
    """Compute average CARs, BMP tests, and by-type summaries."""
    valid = [e for e in event_results if not np.isnan(e.alpha) and len(e.ar) > 0]
    agg = AggregateResult(n_events=len(valid), windows=list(CAR_WINDOWS.keys()))

    if not valid:
        return agg

    # ── BMP test for each CAR window ─────────────────────────────────────────
    for label in CAR_WINDOWS:
        cars = np.array([e.car.get(label, np.nan) for e in valid])
        sigmas = np.array([e.resid_std for e in valid])
        L = CAR_WINDOWS[label][1] - CAR_WINDOWS[label][0] + 1
        sar = cars / (sigmas * np.sqrt(L))  # standardised CAR
        mean_car = float(np.nanmean(cars))
        t_bmp, p_bmp = bmp_test(sar)
        agg.mean_car[label] = mean_car
        agg.bmp_t[label] = t_bmp
        agg.bmp_p[label] = p_bmp

    # ── Event-level DataFrame ─────────────────────────────────────────────────
    rows = []
    for e in valid:
        row = {
            "ticker": e.ticker,
            "event_date": e.event_date,
            "incident_type": e.incident_type,
            "alpha": e.alpha,
            "beta": e.beta,
            "r_squared": e.r_squared,
            "resid_std": e.resid_std,
            "ar0": e.ar0,
            "ar0_t": e.ar0_t,
            "ar0_p": e.ar0_p,
            "vol_pre": e.vol_pre,
            "vol_post": e.vol_post,
            "vol_ratio": e.vol_ratio,
            "vol_f_p": e.vol_f_p,
        }
        for label in CAR_WINDOWS:
            row[f"car_{label}"] = e.car.get(label, np.nan)
            row[f"car_t_{label}"] = e.car_t.get(label, np.nan)
            row[f"car_p_{label}"] = e.car_p.get(label, np.nan)
        rows.append(row)
    agg.event_df = pd.DataFrame(rows)

    # ── By incident type ──────────────────────────────────────────────────────
    key_window = "[-1,+1]"
    col = f"car_{key_window}"
    if col in agg.event_df.columns:
        grp = (
            agg.event_df.groupby("incident_type")[col]
            .agg(["count", "mean", "std"])
            .rename(columns={"count": "N", "mean": "mean_car", "std": "std_car"})
        )
        grp["t_stat"] = grp["mean_car"] / (grp["std_car"] / np.sqrt(grp["N"]))
        grp["p_value"] = grp["t_stat"].apply(
            lambda t: 2 * stats.t.sf(abs(t), df=max(grp["N"].max() - 1, 1))
            if not np.isnan(t) else np.nan
        )
        agg.by_type = grp

    # ── Average AR profile ────────────────────────────────────────────────────
    rel_range = range(-10, 21)
    ar_matrix = []
    for e in valid:
        # Map ar series to relative positions
        if len(e.ar) == 0:
            continue
        t0 = e.event_date
        dates = e.dates
        rel = np.array([(d - t0).days for d in dates])
        # Use business-day relative index stored in ar
        ser = pd.Series(e.ar.values, index=np.arange(-10, -10 + len(e.ar)))
        ar_matrix.append(ser)
    if ar_matrix:
        mat = pd.concat(ar_matrix, axis=1).T
        agg.avg_ar_profile = mat.mean(axis=0)
        agg.avg_car_profile = agg.avg_ar_profile.cumsum()

    return agg
