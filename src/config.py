"""
Central configuration for the Indonesian Stock MLOps Pipeline.
Paths and feature flags. Tickers and sectors come from data/universe/ via universe.py.
"""

# ── LQ45 universe (derived; data/universe/ is the source of truth) ────────────
# Kept for compatibility only. New code should query universe.get_universe().
from universe import get_universe

_UNIVERSE = get_universe()

TICKERS = _UNIVERSE.current_members()

# ── Sector Groupings (for cross-stock features) ───────────────────────────────
_SECTOR_BUCKETS = (
    "banking", "energy_mining", "telco", "consumer",
    "infra_construction", "conglomerate_auto", "tech_other",
)
SECTORS = {
    bucket: sorted(t for t in TICKERS if _UNIVERSE.sector_of(t) == bucket)
    for bucket in _SECTOR_BUCKETS
}

# ── Market Index ───────────────────────────────────────────────────────────────
IHSG_TICKER = "^JKSE"

# ── Date & Path Configuration ──────────────────────────────────────────────────
START_DATE = "2020-01-01"
DATA_RAW_PATH = "data/raw/stocks.csv"
DATA_PROCESSED_PATH = "data/processed/features.parquet"
DATA_PROCESSED_CSV_PATH = "data/processed/features.csv"  # legacy CSV fallback
INTRADAY_CACHE_DIR = "data/intraday"
MODEL_DIR = "mlruns"
MLFLOW_EXPERIMENT = "indonesian-stock-prediction"
MLFLOW_DB = "mlflow.db"

# ── FRED Macro Series ──────────────────────────────────────────────────────────
FRED_SERIES = {
    "wti_oil": "DCOILWTICO",
    "gold_price": "GOLDAMGBD228NLBM",
    "coal_price": "PCOALAUUSDM",
    "nickel_price": "PNICKUSDM",
    "fed_rate": "FEDFUNDS",
    "vix": "VIXCLS",
    "us10y": "DGS10",
    "bi_rate_proxy": "IR3TIB01IDM156N",
}

# ── Google Trends Search Terms ─────────────────────────────────────────────────
TICKER_SEARCH_TERMS = {t: _UNIVERSE.name_of(t) for t in _UNIVERSE.all_tickers()}

# ── Feature Flags (toggle feature categories on/off) ───────────────────────────
FEATURE_FLAGS = {
    "ta_indicators": True,          # ~75 TA indicators from ta library
    "enhanced_mas": True,           # 15 enhanced moving average features
    "volume_profile": True,         # 20 intraday volume profile features
    "ict_suite": True,              # 25 ICT (Smart Money Concepts) features
    "market_context": True,         # 15 market context + cross-stock features
    "idx_fundamentals": True,       # 10 supplementary IDX fundamentals
    "google_trends": True,          # Google Trends sentiment
    "fred_macro": True,             # FRED macroeconomic indicators
    "bi_rate": True,                # Bank Indonesia rate scraping
    "news_sentiment": True,          # newsdata.io + VADER sentiment scores
}

# ── Cache Configuration ────────────────────────────────────────────────────────
CACHE_CONFIG = {
    "intraday_ttl_hours": 4,        # Refetch intraday data if older than 4h
    "fundamentals_ttl_hours": 24,   # Refetch fundamentals daily
    "macro_ttl_hours": 6,           # Refetch macro data every 6 hours
    "rate_limit_delay_seconds": 2,  # Delay between Yahoo Finance API calls
    "max_batch_size": 10,           # Max tickers per batch fetch
}

# ── Training Configuration ─────────────────────────────────────────────────────
TRAINING_CONFIG = {
    "min_rows": 100,                # Minimum rows per ticker to train
    "cv_splits": 5,                 # TimeSeriesSplit folds
    "cv_gap_days": 10,              # Embargo gap between train/val
    "xgb_params": {                 # Base XGBoost hyperparameters
        "n_estimators": 150,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "eval_metric": "logloss",
        "random_state": 42,
    },
    "corr_threshold": 0.95,         # Feature correlation pruning threshold
    "var_threshold": 0.001,         # Low-variance feature removal threshold
    "optuna_trials": 20,            # Hyperparameter tuning trials (--tune flag)
    "tune_top_n_tickers": 10,       # Only tune top-N most liquid tickers
}

# ── Logging Configuration ──────────────────────────────────────────────────────
import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

def get_logger(name: str) -> logging.Logger:
    """Get a configured logger instance."""
    return logging.getLogger(name)