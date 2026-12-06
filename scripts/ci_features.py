"""CI entry point for feature engineering."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from features.pipeline import build_feature_set
from config import DATA_PROCESSED_CSV_PATH
from universe import get_universe
# Every listed ticker, so ex-members and new entrants get feature rows.
build_feature_set('data/raw/stocks.csv', DATA_PROCESSED_CSV_PATH,
                  get_universe().all_tickers(), mode='ci')
