"""
Market context & cross-stock features (~15 features).
IHSG returns, relative strength, beta, breadth, sector features.
Breadth and sector features compare a ticker with the point-in-time LQ45
members on each row date (``universe.Universe``).
"""
import os
import numpy as np
import pandas as pd

# sys.path trick
import sys as _sys
_curr = os.path.dirname(os.path.abspath(__file__))
_parent = os.path.dirname(_curr)
if _parent not in _sys.path:
    _sys.path.insert(0, _parent)

from config import get_logger
from universe import Universe, UniverseError

logger = get_logger(__name__)


def load_ihsg_data(path: str = "data/raw/ihsg.csv") -> pd.DataFrame:
    """Load IHSG index data."""
    if not os.path.exists(path):
        logger.warning("IHSG data not found at %s. Run ingest.py first.", path)
        return pd.DataFrame()
    return pd.read_csv(path, index_col=0, parse_dates=True)


def compute_market_context(df: pd.DataFrame, ihsg: pd.DataFrame,
                           ticker: str) -> pd.DataFrame:
    """Add market context features: IHSG returns, relative strength, beta, breadth.

    Args:
        df: Ticker feature DataFrame (datetime index, must have 'Close')
        ihsg: IHSG index DataFrame (datetime index, must have 'Close')
        ticker: Current ticker symbol

    Returns:
        DataFrame with market context columns appended.
    """
    if ihsg.empty or "Close" not in ihsg.columns:
        for col in ["ihsg_return_1d", "ihsg_return_5d", "relative_strength_1d",
                     "relative_strength_5d", "beta_20d", "correlation_20d"]:
            df[col] = np.nan
        return df

    ticker_close = df["Close"]
    ihsg_close = ihsg["Close"].reindex(df.index, method="ffill")

    df["ihsg_return_1d"] = ihsg_close.pct_change()
    df["ihsg_return_5d"] = ihsg_close.pct_change(periods=5)

    ticker_ret = ticker_close.pct_change()
    df["relative_strength_1d"] = ticker_ret - df["ihsg_return_1d"]
    df["relative_strength_5d"] = ticker_close.pct_change(periods=5) - df["ihsg_return_5d"]

    # Rolling beta (20-day)
    common_idx = df.index.intersection(ihsg.index)
    if len(common_idx) >= 21:
        t_ret = ticker_close.loc[common_idx].pct_change().dropna()
        i_ret = ihsg_close.loc[common_idx].pct_change().dropna()
        rolling_cov = t_ret.rolling(20).cov(i_ret)
        rolling_var = i_ret.rolling(20).var()
        beta = (rolling_cov / rolling_var.replace(0, np.nan)).reindex(df.index)
        df["beta_20d"] = beta.ffill().fillna(1.0)
        df["correlation_20d"] = t_ret.rolling(20).corr(i_ret).reindex(df.index).ffill().fillna(0.0)
    else:
        df["beta_20d"] = 1.0
        df["correlation_20d"] = 0.0

    # USD/IDR stress flag
    if "usdidr_rate" in df.columns and "usdidr_return" in df.columns:
        usdidr_sma20 = df["usdidr_rate"].rolling(20).mean()
        usdidr_std20 = df["usdidr_rate"].rolling(20).std()
        df["usdidr_stress"] = ((df["usdidr_rate"] > usdidr_sma20 + usdidr_std20) &
                               (df["usdidr_return"] > 0)).astype(int)
    else:
        df["usdidr_stress"] = 0

    return df


def _member_mask(dates, columns: list, members_of) -> np.ndarray:
    """``rows x columns`` booleans: is ``columns[j]`` in ``members_of(dates[i])``.

    ``members_of`` is called once per distinct date (the universe also caches
    per date), so the cost is one membership lookup per row, not per row and
    ticker.
    """
    position = {t: j for j, t in enumerate(columns)}
    mask = np.zeros((len(dates), len(columns)), dtype=bool)
    by_date: dict = {}
    for i, d in enumerate(dates):
        cols = by_date.get(d)
        if cols is None:
            cols = [position[t] for t in members_of(d) if t in position]
            by_date[d] = cols
        mask[i, cols] = True
    return mask


def _sector_or_none(universe: Universe, ticker: str):
    try:
        return universe.sector_of(ticker)
    except UniverseError:
        return None


def compute_cross_stock_features(df: pd.DataFrame, ticker: str,
                                 all_ticker_data: dict,
                                 universe: Universe) -> pd.DataFrame:
    """Add point-in-time cross-stock features to an engineered feature frame.

    Every comparison on row date ``d`` is made against the LQ45 members **on
    ``d``** (``universe.members_on(d)``), not against whichever tickers happen to
    be in ``all_ticker_data``, so a stock that has left the index (or not yet
    joined it) contributes nothing to another stock's row on a day it was not a
    member.  The same function runs on the training and the serving path.

    * ``market_breadth`` — fraction of the members on ``d`` that have a close on
      ``d`` whose close is above their previous available close.  Denominator:
      those members with a close on ``d``.  ``0.5`` when there are none.
    * ``market_advance_decline`` — (ups - downs) over the same denominator;
      ``0.0`` when there are none.
    * The sector set on ``d`` is ``universe.sector_peers_on(ticker, d)`` plus the
      ticker itself (it is compared with its own sector's members on ``d`` even
      on rows where it is not a member).
      ``sector_return_1d`` is the mean 1-day return over the set (``0.0`` when no
      member of the set has one), ``sector_relative_strength`` the ticker's
      1-day return minus it, ``sector_rank_5d`` the percentile rank of the
      ticker's 5-day return within the set, and ``sector_volume_ratio`` the
      ticker's volume over the set's mean volume.

    Column presence never depends on dates or on the window passed in: the
    breadth columns are emitted iff more than one ticker in ``all_ticker_data``
    has a ``Close``, and the sector columns iff at least two tickers in
    ``all_ticker_data`` share the ticker's sector.

    Args:
        df: Already-engineered feature DataFrame for the ticker (must have 'Close')
        ticker: Current ticker symbol
        all_ticker_data: Dict of {ticker: DataFrame} with raw OHLCV for every
            ticker that may be a member on some row date (``all_tickers()``)
        universe: The dated LQ45 universe

    Returns:
        Same DataFrame with cross-stock columns appended.
    """
    if df is None or len(df) < 5:
        return df

    index = df.index
    dates = pd.DatetimeIndex(index).date

    closes = {t: d["Close"] for t, d in all_ticker_data.items() if "Close" in d.columns}

    if len(closes) > 1:
        names = list(closes)
        members = _member_mask(dates, names, universe.members_on)
        has_close = np.column_stack([closes[t].reindex(index).notna().to_numpy()
                                     for t in names])
        # "Up" is the close on d against the previous available close in that
        # ticker's own series, exactly as before.
        up = np.column_stack([(closes[t] > closes[t].shift(1))
                              .reindex(index, fill_value=False).to_numpy(dtype=bool)
                              for t in names])
        down = np.column_stack([(closes[t] < closes[t].shift(1))
                                .reindex(index, fill_value=False).to_numpy(dtype=bool)
                                for t in names])
        counted = members & has_close
        total = pd.Series(counted.sum(axis=1), index=index, dtype=float)
        ups = pd.Series((up & counted).sum(axis=1), index=index, dtype=float)
        downs = pd.Series((down & counted).sum(axis=1), index=index, dtype=float)
        has_members = total > 0
        safe_total = total.where(has_members, 1.0)
        df["market_breadth"] = (ups / safe_total).where(has_members, 0.5)
        df["market_advance_decline"] = ((ups - downs) / safe_total).where(has_members, 0.0)

    # Sector features
    sector = _sector_or_none(universe, ticker)
    if sector is not None:
        sec_tickers = [t for t in all_ticker_data if _sector_or_none(universe, t) == sector]
        if len(sec_tickers) > 1:
            in_set = _member_mask(dates, sec_tickers,
                                  lambda d: universe.sector_peers_on(ticker, d))
            if ticker in sec_tickers:
                in_set[:, sec_tickers.index(ticker)] = True

            sec_closes = {t: all_ticker_data[t]["Close"] for t in sec_tickers
                          if "Close" in all_ticker_data[t].columns}
            set_mask = pd.DataFrame(in_set, index=index, columns=sec_tickers)

            rets = pd.DataFrame({t: (c / c.shift(1) - 1).reindex(index)
                                 for t, c in sec_closes.items()},
                                index=index, columns=list(sec_closes))
            sector_return = (rets.where(set_mask[rets.columns])
                             .mean(axis=1).fillna(0.0))
            df["sector_return_1d"] = sector_return

            ticker_ret = df["Close"].pct_change()
            df["sector_relative_strength"] = ticker_ret - sector_return

            # Sector rank (5-day return percentile within the set on that row)
            if sec_closes:
                five_day = pd.DataFrame({t: c.pct_change(periods=5).reindex(index)
                                         for t, c in sec_closes.items()},
                                        index=index, columns=list(sec_closes))
                ranks = five_day.where(set_mask[five_day.columns]).rank(axis=1, pct=True)
                if ticker in ranks.columns:
                    df["sector_rank_5d"] = ranks[ticker]

            # Sector volume ratio (ticker volume over the set's mean volume)
            if "Volume" in df.columns:
                vol_tickers = [t for t in sec_tickers
                               if "Volume" in all_ticker_data[t].columns]
                if vol_tickers:
                    vols = pd.DataFrame({t: all_ticker_data[t]["Volume"].reindex(index)
                                         for t in vol_tickers},
                                        index=index, columns=vol_tickers)
                    avg_sec_vol = vols.where(set_mask[vol_tickers]).mean(axis=1)
                    df["sector_volume_ratio"] = df["Volume"] / avg_sec_vol.replace(0, np.nan)

    return df
