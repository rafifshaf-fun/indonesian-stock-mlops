"""
News Sentiment Feature — newsdata.io + VADER sentiment analysis.

Fetches daily news headlines for each ticker and computes sentiment scores.
Adds as a feature during feature engineering.

Usage:
    python src/news_sentiment.py BBCA.JK          # Single ticker
    python src/news_sentiment.py --all             # All current LQ45 members
    python src/news_sentiment.py --test            # Quick test

Requires:
    pip install vaderSentiment
    pip install nltk
    NEWSAPI_KEY environment variable, holding a newsdata.io key
    (get a free key at https://newsdata.io)
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import requests
import time
from datetime import datetime
import json
from typing import NamedTuple, Optional

from config import CACHE_CONFIG, get_logger
from universe import get_universe

logger = get_logger(__name__)

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False
    # ``logger.warning``, not ``print``: a bare print of this message writes a
    # non-ASCII character to stdout, and on a stream whose encoding cannot carry
    # it (a pipe or a redirect on a cp1252 host) it raises ``UnicodeEncodeError``
    # *during this module's import*.  ``fetch_news_sentiment`` catches every
    # exception, so the whole news path then failed as a silent 0.0 — a
    # dependency notice turning into the very defect this task removes.  Logging
    # is also what the sibling fetcher does for its missing optional dependency
    # (``features/fetchers.py``: fredapi, pytrends), and it is visible to
    # operators instead of only to whatever stdout happens to be attached.
    logger.warning("vaderSentiment not installed — run: pip install vaderSentiment")


class SentimentResult(NamedTuple):
    """A sentiment score together with whether it is a *measurement*.

    ``0.0`` has two entirely different meanings — "the headlines VADER read were
    neutral" and "there was no news product at all" — and this module reported
    both as the same float.  The serving overlay built its ``degraded`` list on
    that ambiguity, so a missing ``NEWSAPI_KEY``, a dead newsdata.io endpoint, a 429
    and an absent ``vaderSentiment`` all arrived as a clean neutral reading, with
    no warning (F8).

    ``score`` is always a float, so a caller that only wants the feature value is
    unaffected.  ``available`` is ``False`` exactly when ``score`` is the
    fallback rather than a computed value, and ``reason`` then names the failure
    in operator-readable terms.

    Ordered ``(score, available, reason)`` so it can be unpacked positionally by
    a caller that does not want to import this class.
    """

    score: float
    available: bool
    reason: Optional[str] = None


#: Reason strings for the failure modes that make a score unavailable.  Each is
#: the reason an operator reads on the overlay's ``warning`` line, so they are
#: distinct and specific rather than one shared "sentiment failed".
NO_NEWSAPI_KEY = "NEWSAPI_KEY is not set"
NO_VADER = "vaderSentiment is not installed"
NEWSDATA_KEY_REJECTED = "newsdata.io rejected the API key (HTTP 401)"
NEWSDATA_PLAN_DENIED = "newsdata.io plan does not allow this request (HTTP 403)"
NEWSDATA_RATE_LIMITED = "newsdata.io rate limit reached (HTTP 429)"
NEWSDATA_CREDITS_EXHAUSTED = "newsdata.io daily credits exhausted (HTTP 429)"

#: ``results.code`` values newsdata.io sends with an HTTP 429.  The status alone
#: cannot tell a rate limit (try again in minutes) from spent daily credits (try
#: again tomorrow), so the code decides.
_RATE_LIMIT_CODES = {"RateLimitExceeded", "TooManyRequests"}
_CREDIT_CODES = {"ApiLimitExceeded", "ApiKeyLimitExceeded"}

# ── Configuration ─────────────────────────────────────────────────────────────
NEWSAPI_KEY = os.environ.get("NEWSAPI_KEY", "")
NEWSDATA_URL = "https://newsdata.io/api/1/latest"
NEWSDATA_MAX_QUERY = 100   # q is capped at 100 characters
NEWSDATA_PAGE_SIZE = 10    # free-plan maximum for ``size``
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "sentiment")
CACHE_TTL_HOURS = 6

# Ticker → search keywords
TICKER_KEYWORDS = {
    "BBCA.JK": "Bank BCA Indonesia",
    "BBRI.JK": "Bank BRI Indonesia",
    "BMRI.JK": "Bank Mandiri Indonesia",
    "BBNI.JK": "Bank BNI Indonesia",
    "BBTN.JK": "Bank BTN Indonesia",
    "BRIS.JK": "Bank Syariah Indonesia",
    "ARTO.JK": "Bank Jago Indonesia",
    "TLKM.JK": "Telkom Indonesia",
    "ISAT.JK": "Indosat Indonesia",
    "EXCL.JK": "XL Axiata Indonesia",
    "TOWR.JK": "Sarana Menara Tower Indonesia",
    "ASII.JK": "Astra International Indonesia",
    "UNTR.JK": "United Tractors Indonesia",
    "ADRO.JK": "Adaro Energy Indonesia",
    "ANTM.JK": "Aneka Tambang Indonesia",
    "PTBA.JK": "Bukit Asam Indonesia",
    "ITMG.JK": "Indo Tambangraya Megah",
    "MEDC.JK": "Medco Energi Indonesia",
    "PGEO.JK": "Pertamina Geothermal Indonesia",
    "INCO.JK": "Vale Indonesia",
    "MDKA.JK": "Merdeka Copper Gold",
    "MBMA.JK": "Merdeka Battery Materials",
    "UNVR.JK": "Unilever Indonesia",
    "ICBP.JK": "Indofood CBP Indonesia",
    "INDF.JK": "Indofood Indonesia",
    "KLBF.JK": "Kalbe Farma Indonesia",
    "SIDO.JK": "Industri Jamu Sido Muncul",
    "GOTO.JK": "GoTo Gojek Tokopedia Indonesia",
    "BREN.JK": "Barito Renewables Energy",
    "AMMN.JK": "Amman Mineral Internasional",
    "CPIN.JK": "Charoen Pokphand Indonesia",
    "JPFA.JK": "JAPFA Comfeed Indonesia",
    "SMGR.JK": "Semen Indonesia",
    "CTRA.JK": "Ciputra Development Indonesia",
    "SMRA.JK": "Summarecon Agung Indonesia",
    "JSMR.JK": "Jasa Marga Indonesia",
    "PGAS.JK": "Perusahaan Gas Negara",
    "AKRA.JK": "AKR Corporindo Indonesia",
    "INKP.JK": "Indah Kiat Pulp Paper",
    "BRPT.JK": "Barito Pacific Indonesia",
    "MAPA.JK": "MAP Aktif Adiperkasa",
    "MAPI.JK": "Mitra Adiperkasa Indonesia",
    "AADI.JK": "Adaro Andalan Indonesia",
    "ADMR.JK": "Adaro Minerals Indonesia",
    "AMRT.JK": "Sumber Alfaria Trijaya",
}

# ── Sentiment Analyzer ────────────────────────────────────────────────────────

_sentiment_analyzer = None

def get_sentiment_analyzer():
    """Lazy-load VADER sentiment analyzer."""
    global _sentiment_analyzer
    if _sentiment_analyzer is None and VADER_AVAILABLE:
        _sentiment_analyzer = SentimentIntensityAnalyzer()
    return _sentiment_analyzer

def analyze_sentiment(texts: list) -> float:
    """Compute average compound sentiment score for a list of texts.

    Returns a score between -1 (very negative) and +1 (very positive).
    Returns 0 if no texts or analyzer unavailable.
    """
    analyzer = get_sentiment_analyzer()
    if analyzer is None or not texts:
        return 0.0

    scores = []
    for text in texts:
        try:
            vs = analyzer.polarity_scores(text)
            scores.append(vs["compound"])
        except Exception:
            continue

    return float(np.mean(scores)) if scores else 0.0


# ── News Fetching ─────────────────────────────────────────────────────────────

def _search_term(ticker: str) -> str:
    """The query for a ticker: a keyword override, else the company name."""
    term = TICKER_KEYWORDS.get(ticker)
    if term is None:
        try:
            term = get_universe().name_of(ticker)
        except Exception:
            term = ticker.replace(".JK", "")
    return term[:NEWSDATA_MAX_QUERY]


def _error_code(body) -> str:
    """``results.code`` from a newsdata.io error body, or '' if there is none."""
    results = body.get("results") if isinstance(body, dict) else None
    if isinstance(results, dict):
        return str(results.get("code") or "")
    return ""


def _fetch_news_with_reason(ticker: str) -> "tuple[list, Optional[str]]":
    """Fetch recent news text from newsdata.io, and say why there is none when there is none.

    One request per ticker: 45 members per 6-hour cache window stays inside the
    free plan (200 credits a day, 30 requests per 15 minutes).  The key travels
    in the ``X-ACCESS-KEY`` header so it never appears in a URL, a log line or an
    exception message.

    Returns:
        ``(texts, reason)``.  Each text is an article's title followed by its
        description when it has one.  ``reason`` is ``None`` only when the
        endpoint answered with at least one usable article; otherwise it names
        the failure.  ``Retry-After`` is reported in the reason, never slept on.
    """
    if not NEWSAPI_KEY:
        logger.debug("No NEWSAPI_KEY set — skipping news fetch for %s", ticker)
        return [], NO_NEWSAPI_KEY

    try:
        r = requests.get(
            NEWSDATA_URL,
            params={"q": _search_term(ticker), "language": "en", "size": NEWSDATA_PAGE_SIZE},
            headers={"X-ACCESS-KEY": NEWSAPI_KEY},
            timeout=10,
        )
    except Exception as e:
        return [], f"newsdata.io request failed ({type(e).__name__}: {e})"

    status = r.status_code
    if status != 200:
        try:
            code = _error_code(r.json())
        except Exception:
            code = ""
        if status == 401:
            return [], NEWSDATA_KEY_REJECTED
        if status == 403:
            return [], NEWSDATA_PLAN_DENIED
        if status in (400, 422):
            return [], f"newsdata.io bad request (HTTP {status}, code {code or 'none'})"
        if status == 429:
            retry = (getattr(r, "headers", None) or {}).get("Retry-After")
            suffix = f"; Retry-After {retry}" if retry else ""
            if code in _RATE_LIMIT_CODES:
                logger.warning("newsdata.io rate limited for %s", ticker)
                return [], NEWSDATA_RATE_LIMITED + suffix
            if code in _CREDIT_CODES:
                logger.warning("newsdata.io daily credits exhausted (%s)", ticker)
                return [], NEWSDATA_CREDITS_EXHAUSTED + suffix
            return [], (f"newsdata.io returned HTTP 429 with unrecognised code "
                        f"{code or 'none'}{suffix}")
        return [], f"newsdata.io returned HTTP {status}"

    try:
        data = r.json()
    except Exception as e:
        return [], f"newsdata.io returned unparseable JSON ({type(e).__name__}: {e})"

    if not isinstance(data, dict) or data.get("status") == "error":
        return [], f"newsdata.io reported an error in a 200 response (code {_error_code(data) or 'none'})"

    results = data.get("results")
    articles = results if isinstance(results, list) else []
    texts = []
    for a in articles:
        title = (a.get("title") or "").strip()
        description = (a.get("description") or "").strip()
        text = f"{title}. {description}" if title and description else (title or description)
        if text:
            texts.append(text)
    if texts:
        logger.debug("Found %d articles for %s", len(texts), ticker)
        return texts, None

    # A 200 with nothing to score is not a neutral reading: VADER was never given
    # text, so the 0.0 that follows is an absent measurement.
    return [], f"newsdata.io returned no articles for {ticker} (HTTP 200)"


def fetch_news(ticker: str) -> list:
    """Fetch recent news text for a ticker via newsdata.io.

    The headline-only view of :func:`_fetch_news_with_reason`: an empty list
    here carries no explanation, so a caller that must tell an unavailable
    source from a quiet one wants that function instead.

    Returns:
        List of article text strings (title plus description), or empty on failure.
    """
    texts, _reason = _fetch_news_with_reason(ticker)
    return texts


# ── Caching ───────────────────────────────────────────────────────────────────

def load_cache(ticker: str) -> dict:
    """Load cached sentiment for a ticker, or empty dict if stale/missing."""
    path = os.path.join(CACHE_DIR, f"{ticker}.json")
    if not os.path.exists(path):
        return {}

    try:
        with open(path) as f:
            data = json.load(f)
        cache_time = datetime.fromisoformat(data.get("cached_at", "2000-01-01"))
        age_hours = (datetime.now() - cache_time).total_seconds() / 3600
        if age_hours < CACHE_TTL_HOURS:
            return data
    except Exception:
        pass

    return {}


def save_cache(ticker: str, data: dict):
    """Save sentiment data to cache."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    data["cached_at"] = datetime.now().isoformat()
    path = os.path.join(CACHE_DIR, f"{ticker}.json")
    with open(path, "w") as f:
        json.dump(data, f)


# ── Main API ──────────────────────────────────────────────────────────────────

def get_ticker_sentiment(ticker: str, force_refresh: bool = False) -> dict:
    """Get sentiment score for a ticker.

    Checks cache first, then fetches fresh news and computes sentiment.

    Returns:
        dict with keys: ticker, sentiment_score, n_articles, n_headlines,
        available, reason.  ``available`` is ``False`` when ``sentiment_score``
        is the fallback ``0.0`` rather than a measurement, and ``reason`` then
        names why.  Both are written to the cache alongside the score, so an
        unavailable reading cannot come back out of the cache looking like a
        neutral one.
    """
    if not force_refresh:
        cached = load_cache(ticker)
        # An entry written before this module recorded ``available`` has unknown
        # provenance: it may be a *failed* fetch cached as a neutral score, which
        # is how a dead key used to be persisted (``data/sentiment/`` is full of
        # ``{"sentiment_score": 0.0, "n_articles": 0}`` from exactly that).  Such
        # an entry is refetched rather than believed — the refetch overwrites it
        # with a marked one, so this costs one call per ticker after an upgrade.
        if cached and "sentiment_score" in cached and "available" in cached:
            return cached

    headlines, reason = _fetch_news_with_reason(ticker)

    if reason is None and get_sentiment_analyzer() is None:
        # The endpoint answered, so the blocker is local: VADER is absent.
        # Deliberately checked *after* the fetch — checking it first would report
        # a missing dependency for a request that never got that far, and a 429
        # has to stay distinguishable from an absent analyser.
        reason = NO_VADER

    score = 0.0 if reason is not None else analyze_sentiment(headlines)
    n_headlines = len(headlines)

    result = {
        "ticker": ticker,
        "sentiment_score": score,
        "n_articles": n_headlines,
        "n_headlines": n_headlines,
        "available": reason is None,
        "reason": reason,
        "fetched_at": datetime.now().isoformat(),
    }

    save_cache(ticker, result)
    return result


def get_all_sentiments(tickers: list = None, force_refresh: bool = False,
                       rate_limit_delay: float = 1.5) -> dict:
    """Get sentiment for all tickers.

    Args:
        tickers: List of tickers (default: current LQ45 members)
        force_refresh: Bypass cache
        rate_limit_delay: Seconds between API calls (newsdata.io free plan: 30 requests per 15 minutes)

    Returns:
        dict of {ticker: sentiment_data}
    """
    if tickers is None:
        tickers = get_universe().current_members()

    results = {}
    for i, ticker in enumerate(tickers):
        logger.info("[%d/%d] Fetching sentiment for %s...", i + 1, len(tickers), ticker)
        result = get_ticker_sentiment(ticker, force_refresh=force_refresh)
        results[ticker] = result
        logger.info("  -> %s: score=%.3f (articles=%d)",
                    ticker, result["sentiment_score"], result["n_articles"])

        if i < len(tickers) - 1:
            time.sleep(rate_limit_delay)

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE INTEGRATION
# ═══════════════════════════════════════════════════════════════════════════════

def get_sentiment_with_status(ticker: str) -> SentimentResult:
    """Get the sentiment score *and* whether it is a measurement.

    This is the seam the serving overlay reads.  A caller that takes the ``0.0``
    without consulting ``available`` is reporting a failure as a successful
    neutral reading, which is F8.

    Never raises — an unavailable source is reported through
    ``available``/``reason`` rather than through an exception, because none of
    the four production failure modes (no ``NEWSAPI_KEY``, a dead endpoint, a
    429, no ``vaderSentiment``) can be detected from the returned value alone,
    and an exception is a shape the real code produces only when something
    outside these four breaks.
    """
    try:
        data = get_ticker_sentiment(ticker)
    except Exception as e:
        return SentimentResult(
            0.0, False, f"sentiment lookup failed ({type(e).__name__}: {e})"
        )

    score = float(data.get("sentiment_score", 0.0))
    if data.get("available", True):
        return SentimentResult(score, True, None)
    return SentimentResult(score, False, data.get("reason") or "sentiment unavailable")


def get_sentiment_feature(ticker: str) -> float:
    """Get sentiment score for use as a feature.

    Returns a float between -1 and 1. Never raises — defaults to 0 on failure.
    The value-only view of :func:`get_sentiment_with_status`, which is what a
    caller needs when "unavailable" must not be presented as "neutral".
    """
    return get_sentiment_with_status(ticker).score


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="News sentiment analysis for LQ45 stocks")
    parser.add_argument("tickers", nargs="*", help="Ticker symbols or --all")
    parser.add_argument("--all", action="store_true", help="All current LQ45 members")
    parser.add_argument("--test", action="store_true", help="Quick test on BBCA.JK")
    parser.add_argument("--force", action="store_true", help="Force refresh (bypass cache)")
    args = parser.parse_args()

    if args.test:
        tickers = ["BBCA.JK"]
    elif args.all:
        tickers = get_universe().current_members()
    elif args.tickers:
        tickers = args.tickers
    else:
        parser.print_help()
        sys.exit(1)

    if not NEWSAPI_KEY:
        print("=" * 60)
        print("newsdata.io key not found! Set NEWSAPI_KEY environment variable.")
        print("Get a free key at: https://newsdata.io")
        print("")
        print("Testing with sample headlines instead (no API key)...")
        print("=" * 60)

    results = get_all_sentiments(tickers, force_refresh=args.force)

    print("\n=== Sentiment Results ===")
    print(f"{'Ticker':<12} {'Score':>8} {'Articles':>10}")
    print("-" * 32)
    for t, d in sorted(results.items(), key=lambda x: x[1]["sentiment_score"], reverse=True):
        print(f"{t:<12} {d['sentiment_score']:>8.3f} {d['n_articles']:>10}")

    if not NEWSAPI_KEY:
        print("\n⚠️  No NEWSAPI_KEY set. Showing cached/sample data.")
        print("   To use real news: set NEWSAPI_KEY env var and re-run.")
