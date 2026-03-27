"""
Stock data fetching module.
Tries yfinance first; falls back to realistic synthetic data if network is unavailable.
"""

from __future__ import annotations

import hashlib
import warnings
from datetime import timedelta

import numpy as np
import pandas as pd

# ── ticker metadata used by synthetic generator ─────────────────────────────
TICKER_PARAMS = {
    # ticker: (annual_mean_return, annual_vol, beta_vs_market)
    "MSFT": (0.22, 0.27, 1.10),
    "GOOGL": (0.18, 0.28, 1.05),
    "AMZN": (0.20, 0.32, 1.15),
    "META": (0.15, 0.38, 1.20),
    "AAPL": (0.20, 0.24, 1.00),
    "TSLA": (0.25, 0.65, 1.80),
    "IBM":  (0.06, 0.22, 0.85),
    "CRWD": (0.30, 0.55, 1.60),
    "UBER": (0.10, 0.45, 1.30),
    "SPY":  (0.10, 0.16, 1.00),  # market proxy
}

MARKET_TICKER = "SPY"


# ── helpers ──────────────────────────────────────────────────────────────────

def _seed_from_ticker_date(ticker: str, start: pd.Timestamp) -> int:
    """Deterministic seed so synthetic returns are reproducible."""
    key = f"{ticker}_{start.date()}"
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % (2**31)


def _generate_synthetic_prices(
    ticker: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    market_returns: pd.Series | None = None,
) -> pd.Series:
    """
    Simulate daily closing prices for *ticker* from *start* to *end*.
    If *market_returns* is provided, stock returns are generated with the
    specified beta to create realistic co-movement.
    """
    mu_ann, sigma_ann, beta = TICKER_PARAMS.get(ticker, (0.10, 0.25, 1.0))
    mu_daily = mu_ann / 252
    sigma_daily = sigma_ann / np.sqrt(252)

    bdays = pd.bdate_range(start, end)
    n = len(bdays)
    rng = np.random.default_rng(_seed_from_ticker_date(ticker, start))

    if market_returns is not None and ticker != MARKET_TICKER:
        # Ri = alpha + beta*Rm + epsilon
        mkt = market_returns.reindex(bdays).fillna(0).values
        alpha = mu_daily - beta * (0.10 / 252)
        idio_vol = sigma_daily * np.sqrt(max(1 - 0.6, 0.2))
        eps = rng.normal(0, idio_vol, n)
        ret = alpha + beta * mkt + eps
    else:
        ret = rng.normal(mu_daily, sigma_daily, n)

    # Start price ~$100 for simplicity
    prices = 100.0 * np.exp(np.cumsum(ret))
    return pd.Series(prices, index=bdays, name=ticker)


def _download_yfinance(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Attempt to download Adjusted Close prices from Yahoo Finance."""
    import yfinance as yf  # lazy import so missing package doesn't break module
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = yf.download(
            tickers,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
        )
    if raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"] if "Close" in raw.columns.get_level_values(0) else raw.iloc[:, :len(tickers)]
    else:
        prices = raw[["Close"]] if "Close" in raw.columns else raw
    prices = prices.dropna(how="all")
    return prices


def get_prices(
    tickers: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    force_synthetic: bool = False,
) -> pd.DataFrame:
    """
    Return daily closing price DataFrame indexed by business date.
    Columns = ticker symbols.  Tries yfinance; falls back to synthetic data.
    """
    all_tickers = list(set(tickers + [MARKET_TICKER]))
    start_str = start.strftime("%Y-%m-%d")
    end_str = end.strftime("%Y-%m-%d")

    if not force_synthetic:
        try:
            prices = _download_yfinance(all_tickers, start_str, end_str)
            if not prices.empty and prices.shape[0] > 30:
                prices.columns = [c.upper() for c in prices.columns]
                print(f"[stock_data] Downloaded real prices for: {list(prices.columns)}")
                return prices
        except Exception as exc:
            print(f"[stock_data] yfinance unavailable ({exc}); using synthetic data.")

    print("[stock_data] Generating synthetic price data.")
    # Generate market first, then individual stocks with correlated returns
    mkt_prices = _generate_synthetic_prices(MARKET_TICKER, start, end)
    mkt_rets = mkt_prices.pct_change().fillna(0)

    frames: dict[str, pd.Series] = {MARKET_TICKER: mkt_prices}
    for tkr in all_tickers:
        if tkr == MARKET_TICKER:
            continue
        frames[tkr] = _generate_synthetic_prices(tkr, start, end, mkt_rets)

    df = pd.DataFrame(frames)
    df.index.name = "Date"
    return df


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Convert price levels to simple log-returns."""
    return np.log(prices / prices.shift(1)).dropna()


# ── convenience wrappers ─────────────────────────────────────────────────────

def get_returns_for_event(
    ticker: str,
    event_date: pd.Timestamp,
    est_window: tuple[int, int] = (-252, -21),
    evt_window: tuple[int, int] = (-10, 20),
    force_synthetic: bool = False,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Return (stock_returns, market_returns, event_flag) for one event.

    Parameters
    ----------
    ticker       : stock ticker
    event_date   : event date (may be weekend/holiday — snapped to next bday)
    est_window   : (t_start, t_end) in trading days relative to event
    evt_window   : (t_start, t_end) in trading days relative to event

    Returns
    -------
    ret_stock, ret_market, event_index  (aligned pd.Series)
    """
    # Snap event date to nearest business day
    bdays = pd.bdate_range(
        event_date - timedelta(days=5), event_date + timedelta(days=5)
    )
    event_bday = bdays[bdays >= event_date][0]

    total_start = event_bday + pd.tseries.offsets.BDay(est_window[0] - 5)
    total_end = event_bday + pd.tseries.offsets.BDay(evt_window[1] + 5)

    prices = get_prices([ticker], total_start, total_end, force_synthetic)
    returns = compute_returns(prices)

    # Locate event day in returns index
    rets_dates = returns.index
    if event_bday not in rets_dates:
        # Snap to next available date
        event_bday = rets_dates[rets_dates >= event_bday][0]

    event_pos = rets_dates.get_loc(event_bday)

    est_start_pos = max(0, event_pos + est_window[0])
    est_end_pos = max(0, event_pos + est_window[1])
    evt_start_pos = max(0, event_pos + evt_window[0])
    evt_end_pos = min(len(rets_dates) - 1, event_pos + evt_window[1])

    all_pos = slice(est_start_pos, evt_end_pos + 1)
    ret_stock = returns[ticker].iloc[all_pos] if ticker in returns.columns else returns.iloc[:, 0].iloc[all_pos]
    ret_market = returns[MARKET_TICKER].iloc[all_pos]

    # Tag positions
    n_est = est_end_pos - est_start_pos + 1
    n_evt = evt_end_pos - evt_start_pos + 1

    return ret_stock, ret_market, event_bday


if __name__ == "__main__":
    prices = get_prices(["MSFT", "GOOGL"], pd.Timestamp("2022-01-01"), pd.Timestamp("2023-12-31"))
    print(prices.tail())
    rets = compute_returns(prices)
    print(rets.describe())
