import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
from config import (
    IHSG_TICKER, DATA_RAW_PATH, START_DATE,
    FEATURE_FLAGS, CACHE_CONFIG, get_logger,
)

from universe import get_universe

warnings.filterwarnings("ignore")
logger = get_logger(__name__)

DATA_PATH = DATA_RAW_PATH
GLOBAL_START_DATE = START_DATE

def get_last_date(path: str) -> str:
    """Reads the existing dataset to find the last fetched date."""
    if not os.path.exists(path):
        return GLOBAL_START_DATE
        
    try:
        # Load with MultiIndex headers (yfinance format)
        df = pd.read_csv(path, header=[0, 1], index_col=0, parse_dates=True)
        if df.empty:
            return GLOBAL_START_DATE
        
        last_date = df.index[-1]
        return last_date.strftime("%Y-%m-%d")
    except Exception as e:
        print(f"[WARN] Could not read existing data ({e}). Defaulting to full history.")
        return GLOBAL_START_DATE

def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Runs quality checks and warns about bad data."""
    if df.empty:
        return df
        
    # Group_by="ticker" means level 0 is Ticker, level 1 is OHLCV
    tickers_downloaded = set([col[0] for col in df.columns if isinstance(col, tuple)])
    
    for ticker in tickers_downloaded:
        try:
            ticker_df = df[ticker].copy()
            
            # Check 1: Zero Volume - fill from prior day (weekend/holiday/API gap)
            if 'Volume' in ticker_df.columns:
                zero_vol = ticker_df[ticker_df['Volume'] == 0]
                if not zero_vol.empty:
                    vol_fixed = ticker_df['Volume'].replace(0, np.nan).ffill().fillna(0)
                    df.loc[:, (ticker, 'Volume')] = vol_fixed.values
                    print(f" [WARN] {ticker} had {len(zero_vol)} zero-volume days - filled from prior day.")
            
            # Check 2: Unrealistic Price Drops (Usually an unadjusted stock split)
            if 'Close' in ticker_df.columns:
                returns = ticker_df['Close'].pct_change()
                extreme_drops = returns[returns < -0.50]  # Drops > 50% in one day
                if not extreme_drops.empty:
                    bad_dates = extreme_drops.index.strftime('%Y-%m-%d').tolist()
                    print(f" [CRITICAL] {ticker} dropped >50% on {bad_dates}. Likely an unadjusted stock split!")
                    
        except KeyError:
            continue
            
    return df

PRICE_FIELDS = ("Open", "High", "Low", "Close", "Volume")


def _download(tickers: list, start: str, end: str) -> pd.DataFrame:
    """One yfinance download shaped (ticker, field); validated; empty frame if nothing came back."""
    df = yf.download(
        tickers,
        start=start,
        end=end,
        group_by="ticker",
        auto_adjust=True,
        progress=False,
    )
    if df.empty:
        return df
    if not isinstance(df.columns, pd.MultiIndex) and len(tickers) == 1:
        df.columns = pd.MultiIndex.from_product([[tickers[0]], df.columns])
    # Only the five price fields belong in the file.  For a suspended ticker Yahoo
    # can add an all-NaN "Adj Close" even with auto_adjust=True; kept, the merge
    # made it a column for every date and the loader's dropna removed every row.
    df = df.loc[:, df.columns.get_level_values(1).isin(PRICE_FIELDS)]
    return validate_data(df)


def _read_existing(path: str):
    """The existing CSV, or None when it is absent, unreadable or empty."""
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path, header=[0, 1], index_col=0, parse_dates=True)
    except Exception as e:
        print(f"[WARN] Could not read existing data ({e}). Defaulting to full history.")
        return None
    return None if df.empty else df


def fetch_and_update(tickers: list, path: str):
    # yfinance 'end' date is exclusive, so we add 1 day to ensure we get today's data
    end_date = (datetime.today() + timedelta(days=1)).strftime("%Y-%m-%d")
    df_old = _read_existing(path)

    if df_old is None:
        present, absent = [], list(tickers)
    else:
        known = set(df_old.columns.get_level_values(0))
        present = [t for t in tickers if t in known]
        absent = [t for t in tickers if t not in known]

    frames = []
    if present:
        start_date = get_last_date(path)
        print(f"Fetching {len(present)} tickers from {start_date} to {end_date}...")
        df_inc = _download(present, start_date, end_date)
        if df_inc.empty:
            print("[INFO] No new data found on Yahoo Finance.")
        else:
            frames.append(df_inc)

    if absent:
        print(f"Backfilling {len(absent)} tickers from {GLOBAL_START_DATE} to {end_date}...")
        df_back = _download(absent, GLOBAL_START_DATE, end_date)
        returned = set()
        if not df_back.empty:
            has_data = df_back.notna().any()
            returned = {t for t in df_back.columns.get_level_values(0).unique()
                        if has_data[t].any()}
            df_back = df_back.loc[:, df_back.columns.get_level_values(0).isin(returned)]
        for t in absent:
            if t not in returned:
                logger.warning("No data returned for new ticker %s; it is not added to %s", t, path)
        if returned:
            frames.append(df_back)

    if not frames:
        return

    # Existing rows stay; fresh values win where present (keep-last semantics for overlapping
    # dates) but a NaN never overwrites a value already in the file.
    df_combined = df_old
    for frame in frames:
        df_combined = frame if df_combined is None else frame.combine_first(df_combined)
    df_combined = df_combined[~df_combined.index.duplicated(keep='last')].sort_index()
    if df_old is not None:
        cols = list(df_old.columns) + [c for c in df_combined.columns if c not in df_old.columns]
        df_combined = df_combined.reindex(
            columns=pd.MultiIndex.from_tuples(cols, names=df_old.columns.names))
        print(f"[INFO] Incremental update: added {len(df_combined) - len(df_old)} new days, "
              f"{len(absent)} tickers considered for backfill.")
    else:
        print(f"[INFO] Full download: {len(df_combined)} days.")

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df_combined.to_csv(path)
    print(f"[OK] Saved {len(df_combined)} total rows to {path}")

def fetch_ihsg_index():
    """Fetch IHSG (^JKSE) index data for market context features."""
    path = "data/raw/ihsg.csv"
    os.makedirs(os.path.dirname(path), exist_ok=True)

    end_date = (datetime.today() + timedelta(days=1)).strftime("%Y-%m-%d")
    start_date = GLOBAL_START_DATE

    if os.path.exists(path):
        try:
            existing = pd.read_csv(path, index_col=0, parse_dates=True)
            if not existing.empty:
                start_date = existing.index[-1].strftime("%Y-%m-%d")
        except Exception:
            pass

    if start_date >= (datetime.today() - timedelta(days=1)).strftime("%Y-%m-%d"):
        logger.info("IHSG data already up to date.")
        return

    logger.info("Fetching IHSG (%s) from %s to %s...", IHSG_TICKER, start_date, end_date)
    try:
        df = yf.download(IHSG_TICKER, start=start_date, end=end_date, progress=False)
        if df.empty:
            logger.warning("No IHSG data returned.")
            return

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)

        if os.path.exists(path):
            old = pd.read_csv(path, index_col=0, parse_dates=True)
            df = pd.concat([old, df])
            df = df[~df.index.duplicated(keep="last")]
            df.sort_index(inplace=True)

        df.to_csv(path)
        logger.info("IHSG data saved: %d rows to %s", len(df), path)
    except Exception as e:
        logger.warning("Failed to fetch IHSG: %s", e)

def download_intraday_data(ticker: str, interval: str = "5m", period: str = "5d",
                           cache_dir: str = "data/intraday") -> pd.DataFrame:
    """Download intraday data for a ticker with caching.

    Args:
        ticker: Stock ticker (e.g. 'BBCA.JK')
        interval: Intraday interval ('1m', '5m', '15m', '60m')
        period: Lookback period ('1d', '5d', '1mo')
        cache_dir: Directory to cache intraday parquet files

    Returns:
        DataFrame with intraday OHLCV data, or empty DataFrame on failure.
    """
    import time as _time

    cache_file = os.path.join(cache_dir, f"{ticker}_{interval}.parquet")
    ttl = CACHE_CONFIG.get("intraday_ttl_hours", 4) * 3600

    # Check cache
    if os.path.exists(cache_file):
        try:
            cache_age = _time.time() - os.path.getmtime(cache_file)
            if cache_age < ttl:
                df = pd.read_parquet(cache_file)
                if not df.empty:
                    return df
        except Exception:
            pass  # Cache invalid, refetch

    # Download with rate limiting
    _time.sleep(CACHE_CONFIG.get("rate_limit_delay_seconds", 2))
    try:
        df = yf.download(ticker, interval=interval, period=period, progress=False)
        if df.empty:
            return pd.DataFrame()

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)

        os.makedirs(cache_dir, exist_ok=True)
        df.to_parquet(cache_file)
        return df
    except Exception as e:
        logger.warning("Intraday download failed for %s: %s", ticker, e)
        return pd.DataFrame()

def main():
    # Every stock ever recorded as a member: ex-members keep their price history current so a
    # rejoining stock has no gap and backtests have data.
    tickers = get_universe().all_tickers()
    print(f"Checking {len(tickers)} LQ45 tickers (current and former members)...")
    fetch_and_update(tickers, DATA_PATH)

    if FEATURE_FLAGS.get("market_context", True):
        print(f"Fetching IHSG index ({IHSG_TICKER})...")
        fetch_ihsg_index()


if __name__ == "__main__":
    main()
