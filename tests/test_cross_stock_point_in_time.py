"""Cross-stock features are computed over the point-in-time LQ45 members.

A synthetic 4-ticker universe (``index_size=3``) drives every test:

* ``A.JK``, ``C.JK`` and ``D.JK`` are ``banking``; ``B.JK`` is ``consumer``.
* ``A``, ``B`` and ``C`` are members from day 1; ``D`` replaces ``C`` on day 6.
* Every ticker trades on every row, before day 1 and after it, so a stock that
  is not a member still has a close the features must ignore.

Day ``k`` is row ``OFFSET + k - 1`` of the price history, so rows before day 1
fall before the universe begins (no members at all).

Fully offline: the universe CSVs and the price/IHSG files are written under
``tmp_path`` and every fetcher the training pipeline calls is stubbed.
"""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from market_calendar import is_trading_day
from universe import Universe

# ``serve`` imports mlflow (opentelemetry's deprecated importlib.metadata use)
# and declares a FastAPI ``on_event`` handler; both warn at import.  Scoped to
# those two messages exactly as in tests/test_serve_parity.py.
pytestmark = [
    pytest.mark.filterwarnings(
        "ignore:SelectableGroups dict interface is deprecated:DeprecationWarning"
    ),
    pytest.mark.filterwarnings(
        r"ignore:(?s).*on_event is deprecated.*:DeprecationWarning"
    ),
]

TICKERS = ("A.JK", "B.JK", "C.JK", "D.JK")
SECTOR = {"A.JK": "banking", "B.JK": "consumer", "C.JK": "banking", "D.JK": "banking"}
N_ROWS = 120
OFFSET = 100            # row index of day 1
FIRST_DAY = date(2025, 6, 2)

CROSS_STOCK_COLUMNS = (
    "market_breadth", "market_advance_decline",
    "sector_return_1d", "sector_relative_strength",
    "sector_rank_5d", "sector_volume_ratio",
)
SECTOR_COLUMNS = CROSS_STOCK_COLUMNS[2:]


def _trading_days(n: int) -> list[date]:
    days, day = [], FIRST_DAY
    while len(days) < n:
        if is_trading_day(day):
            days.append(day)
        day += timedelta(days=1)
    return days


DAYS = _trading_days(N_ROWS)
INDEX = pd.DatetimeIndex([pd.Timestamp(d) for d in DAYS], name="Date")


def day(k: int) -> pd.Timestamp:
    """The row date of universe day ``k`` (1-based)."""
    return INDEX[OFFSET + k - 1]


def _write_universe(root) -> Universe:
    """Same CSV-writing approach as tests/test_universe.py::make_universe."""
    def write(name, header, rows):
        lines = [",".join(header)] + [",".join(row) for row in rows]
        (root / name).write_text("\n".join(lines) + "\n", encoding="utf-8")

    d1, d5, d6 = (str(day(k).date()) for k in (1, 5, 6))
    write("securities.csv", ["ticker", "name", "sector"],
          [(t, t[0], SECTOR[t]) for t in TICKERS])
    write("lq45_membership.csv", ["ticker", "start", "end", "source"], [
        ("A.JK", d1, "", "IDX-1"),
        ("B.JK", d1, "", "IDX-1"),
        ("C.JK", d1, d5, "IDX-1"),
        ("D.JK", d6, "", "IDX-2"),
    ])
    write("lq45_reviews.csv", ["effective", "announced", "source", "changes"], [
        (d1, "", "IDX-1", ""),
        (d6, "", "IDX-2", "-C +D"),
    ])
    return Universe.load(root, index_size=3)


# Hand-set closes on the rows the assertions read; a seeded walk everywhere else.
#   day 2 -> day 3: A up, B down, C down, D up      (D is not yet a member)
#   day 6 -> day 7: A +2%, B flat, C -10%, D +4%    (C has left, D has joined)
_PINNED = {
    2: {"A.JK": 100.0, "B.JK": 100.0, "C.JK": 100.0, "D.JK": 100.0},
    3: {"A.JK": 101.0, "B.JK": 99.0, "C.JK": 99.0, "D.JK": 105.0},
    6: {"A.JK": 100.0, "B.JK": 100.0, "C.JK": 100.0, "D.JK": 100.0},
    7: {"A.JK": 102.0, "B.JK": 100.0, "C.JK": 90.0, "D.JK": 104.0},
}


def _ohlcv() -> pd.DataFrame:
    frames = {}
    for i, ticker in enumerate(TICKERS):
        rng = np.random.default_rng(7 + i)
        close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, N_ROWS)))
        for k, closes in _PINNED.items():
            close[OFFSET + k - 1] = closes[ticker]
        close = np.round(close, 4)
        frames[ticker] = pd.DataFrame({
            "Open": np.round(close * 0.999, 4),
            "High": np.round(close * 1.01, 4),
            "Low": np.round(close * 0.99, 4),
            "Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, N_ROWS).astype("int64"),
        }, index=INDEX)
    df = pd.concat(frames, axis=1)
    df.columns = df.columns.set_names(["Ticker", "Price"])
    return df


def _ihsg() -> pd.DataFrame:
    rng = np.random.default_rng(99)
    close = np.round(7_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, N_ROWS))), 2)
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close,
                         "Volume": np.full(N_ROWS, 1_000_000)}, index=INDEX)


@pytest.fixture
def uni(tmp_path):
    root = tmp_path / "universe"
    root.mkdir()
    return _write_universe(root)


@pytest.fixture
def raw():
    return _ohlcv()


@pytest.fixture
def all_ticker_data(raw):
    return {t: raw[t].copy() for t in TICKERS}


def _cross(ticker, all_ticker_data, uni):
    from features.market import compute_cross_stock_features
    return compute_cross_stock_features(
        all_ticker_data[ticker].copy(), ticker, all_ticker_data, uni)


def test_breadth_counts_only_members_on_each_date(all_ticker_data, uni):
    out = _cross("A.JK", all_ticker_data, uni)

    # Day 3: members A, B, C — A up, B and C down.  D rises too, but D is not a
    # member yet, so it is in neither the numerator nor the denominator.
    assert out.loc[day(3), "market_breadth"] == pytest.approx(1 / 3)
    assert out.loc[day(3), "market_advance_decline"] == pytest.approx((1 - 2) / 3)

    # Day 7: members A, B, D — A and D up, B flat.  C fell 10% but has left.
    assert out.loc[day(7), "market_breadth"] == pytest.approx(2 / 3)
    assert out.loc[day(7), "market_advance_decline"] == pytest.approx(2 / 3)

    # Before day 1 nobody is a member: the existing fallback values.
    before = out.loc[out.index < day(1)]
    assert (before["market_breadth"] == 0.5).all()
    assert (before["market_advance_decline"] == 0.0).all()


def test_sector_peers_change_with_membership(all_ticker_data, uni):
    a = _cross("A.JK", all_ticker_data, uni)

    # Day 7: A's banking peers are A and D (C has left).  C's -10% is excluded.
    assert a.loc[day(7), "sector_return_1d"] == pytest.approx((0.02 + 0.04) / 2)
    assert a.loc[day(7), "sector_relative_strength"] == pytest.approx(0.02 - 0.03)

    vol = {t: all_ticker_data[t]["Volume"] for t in TICKERS}
    expected_ratio = vol["A.JK"][day(7)] / ((vol["A.JK"][day(7)] + vol["D.JK"][day(7)]) / 2)
    assert a.loc[day(7), "sector_volume_ratio"] == pytest.approx(expected_ratio)

    five = {t: all_ticker_data[t]["Close"].pct_change(periods=5)[day(7)] for t in TICKERS}
    expected_rank = 1.0 if five["A.JK"] > five["D.JK"] else 0.5
    assert a.loc[day(7), "sector_rank_5d"] == pytest.approx(expected_rank)

    # Day 3: A's banking peers are A and C (D has not joined).
    assert a.loc[day(3), "sector_return_1d"] == pytest.approx((0.01 - 0.01) / 2)

    # A non-member is still compared with its own sector's members on that day:
    # C after its exit (A, D and C itself) and D before its entry (A, C and D).
    c = _cross("C.JK", all_ticker_data, uni)
    assert c.loc[day(7), "sector_return_1d"] == pytest.approx((0.02 + 0.04 - 0.10) / 3)
    d = _cross("D.JK", all_ticker_data, uni)
    assert d.loc[day(3), "sector_return_1d"] == pytest.approx((0.01 - 0.01 + 0.05) / 3)


def test_column_presence_is_static(all_ticker_data, uni):
    # B is the only consumer stock: no sector peers anywhere, so no sector columns,
    # while the breadth columns are emitted for it as for everyone.
    b = _cross("B.JK", all_ticker_data, uni)
    assert not set(SECTOR_COLUMNS) & set(b.columns)
    assert {"market_breadth", "market_advance_decline"} <= set(b.columns)

    # The sector gate counts tickers present in the data, not members on a date:
    # A with only C as a banking neighbour still gets every sector column,
    # including on rows where C is not a member.
    only_ac = {t: all_ticker_data[t] for t in ("A.JK", "C.JK")}
    a = _cross("A.JK", only_ac, uni)
    assert set(SECTOR_COLUMNS) <= set(a.columns)
    # Day 7: C has left and D is absent from the data, so A is compared with itself.
    assert a.loc[day(7), "sector_return_1d"] == pytest.approx(0.02)

    # A single ticker with a close: no breadth and no sector columns.
    alone = _cross("A.JK", {"A.JK": all_ticker_data["A.JK"]}, uni)
    assert not set(CROSS_STOCK_COLUMNS) & set(alone.columns)


@pytest.fixture
def offline(monkeypatch):
    import requests
    import yfinance as yf

    attempts = []

    def explode(*args, **kwargs):
        attempts.append(f"{args[:1]!r}"[:80])
        raise AssertionError("cross-stock tests must never use the network")

    monkeypatch.setattr(requests, "get", explode)
    monkeypatch.setattr(requests, "post", explode)
    monkeypatch.setattr(yf, "download", explode)
    monkeypatch.setattr(yf, "Ticker", explode)
    yield
    assert attempts == [], f"network calls attempted: {attempts}"


def test_training_and_serving_compute_the_same_last_row(
        offline, raw, uni, tmp_path, monkeypatch):
    import features.fetchers as fetchers
    import features.pipeline as pipeline
    import serve

    stocks_path = tmp_path / "stocks.csv"
    raw.to_csv(stocks_path)
    ihsg_path = tmp_path / "ihsg.csv"
    _ihsg().to_csv(ihsg_path)

    # ── Training: the real build_feature_set over the synthetic CSV ──────────
    monkeypatch.setattr(pipeline, "get_universe", lambda: uni)
    monkeypatch.setattr(pipeline, "fetch_usdidr", lambda start, end: pd.DataFrame())
    monkeypatch.setattr(pipeline, "fetch_fred_macro", lambda start, end: pd.DataFrame())
    monkeypatch.setattr(pipeline, "fetch_bi_rate", lambda start, end: pd.Series(dtype=float))
    monkeypatch.setattr(pipeline, "fetch_fundamentals", lambda ticker: {})
    monkeypatch.setattr(pipeline, "fetch_idx_fundamentals", lambda ticker: {})
    monkeypatch.setattr(pipeline, "load_ihsg_data", lambda: _ihsg())

    out_path = tmp_path / "features.parquet"
    pipeline.build_feature_set(str(stocks_path), str(out_path), uni.all_tickers(), mode="ci")
    training = pd.read_parquet(out_path)
    assert sorted(training["ticker"].unique()) == list(TICKERS)

    # ── Serving: the real loader and build_inference_features ───────────────
    monkeypatch.setattr(serve, "get_universe", lambda: uni)
    monkeypatch.setattr(serve, "UNIVERSE_RAW_PATH", str(stocks_path))
    monkeypatch.setattr(serve, "IHSG_PATH", str(ihsg_path))
    monkeypatch.setattr(serve, "_universe_context", None)
    monkeypatch.setattr(serve, "_usdidr_cache", pd.DataFrame())
    monkeypatch.setattr(serve, "_fred_cache", pd.DataFrame())
    monkeypatch.setattr(serve, "_bi_cache", pd.Series(dtype=float))
    monkeypatch.setattr(fetchers, "fetch_news_sentiment", lambda ticker: 0.0)

    # The loader must key every listed ticker, including C, which left on day 6.
    _raw, _ihsg_frame, loaded = serve.load_universe_context()
    assert sorted(loaded) == list(TICKERS)
    assert serve.CROSS_STOCK_WINDOW_ROWS < N_ROWS - 1, "window not exercised"

    for ticker in TICKERS:
        rows = training[training["ticker"] == ticker]
        last = rows.index[-1]
        assert last > day(6), "the compared row must fall after the membership change"
        history = raw[ticker].dropna().loc[:last].copy()
        served = serve.build_inference_features(history, ticker, {})
        assert list(served.index) == [last]

        expected_cols = CROSS_STOCK_COLUMNS if SECTOR[ticker] == "banking" \
            else CROSS_STOCK_COLUMNS[:2]
        missing = [c for c in expected_cols if c not in served.columns]
        assert missing == [], f"{ticker}: serving did not build {missing}"
        if SECTOR[ticker] != "banking":
            assert not set(SECTOR_COLUMNS) & set(served.columns)
            assert rows[list(SECTOR_COLUMNS)].isna().all().all()

        for col in expected_cols:
            got, want = served[col].iloc[0], rows[col].iloc[-1]
            assert not pd.isna(want), f"{ticker} {col}: training value is NaN"
            assert got == want, f"{ticker} {col}: serving {got!r} != training {want!r}"
