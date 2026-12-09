"""Serving answers by membership (dynamic LQ45 universe, Task 8).

``TestClient(serve.app)`` is constructed directly and never entered, so no startup
hook runs; the startup function is called by hand.  The universe is synthetic, the
clock is a mutable cell patched where ``serve`` and ``universe`` look it up, and
``yf.download`` raises if anything reaches it, so "refused before any network call"
is an assertion rather than a hope.
"""
import asyncio
import logging
import warnings
from datetime import date

import pytest

from .test_universe import make_universe

with warnings.catch_warnings(record=True):
    warnings.simplefilter("always")
    from fastapi.testclient import TestClient

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message="SelectableGroups dict interface is deprecated",
        category=DeprecationWarning,
    )
    warnings.filterwarnings(
        "ignore", message=r"(?s).*on_event is deprecated.*",
        category=DeprecationWarning,
    )
    import serve

import universe as universe_module
from model_store import ModelNotFound

pytestmark = [
    pytest.mark.filterwarnings(
        "ignore:SelectableGroups dict interface is deprecated:DeprecationWarning"
    ),
    pytest.mark.filterwarnings(
        r"ignore:(?s).*on_event is deprecated.*:DeprecationWarning"
    ),
]

SECURITIES = [
    ("A.JK", "Alpha", "banking"),
    ("B.JK", "Beta", "banking"),
    ("C.JK", "Gamma", "consumer"),
    ("D.JK", "Delta", "banking"),
    ("E.JK", "Epsilon", "telco"),
    ("W.JK", "Whiskey", "telco"),
]
# A leaves after 2026-01-09, D joins 2026-01-12, C leaves after 2026-02-27, E joins
# 2026-03-02.  W is listed but has never been a member.
SPELLS = [
    ("A.JK", "2026-01-05", "2026-01-09", "IDX-1"),
    ("B.JK", "2026-01-05", "", "IDX-1"),
    ("C.JK", "2026-01-05", "2026-02-27", "IDX-1"),
    ("D.JK", "2026-01-12", "", "IDX-2"),
    ("E.JK", "2026-03-02", "", "IDX-3"),
]
REVIEWS = [
    ("2026-01-05", "2025-12-29", "IDX-1", ""),
    ("2026-01-12", "2026-01-05", "IDX-2", "-A +D"),
    ("2026-03-02", "2026-02-20", "IDX-3", "-C +E"),
]

UNKNOWN_DETAIL = "Unknown ticker {t}: it has never been an LQ45 member"
LEFT_DETAIL = ("{t} was last an LQ45 member on {d} (removed effective {e}); "
               "predictions stopped")
JOINS_DETAIL = "{t} joins LQ45 on {d}; predictions start then"
NO_MODEL_DETAIL = "{t} is an LQ45 member but has no trained model yet"


class Clock:
    def __init__(self, today):
        self.today = today

    def __call__(self):
        return self.today


@pytest.fixture
def world(tmp_path, monkeypatch):
    uni = make_universe(
        tmp_path, securities=SECURITIES, spells=SPELLS, reviews=REVIEWS, index_size=3
    )
    clock = Clock(date(2026, 1, 12))
    monkeypatch.setattr(serve, "get_universe", lambda: uni)
    monkeypatch.setattr(serve, "wib_today", clock)
    monkeypatch.setattr(universe_module, "wib_today", clock)

    downloads = []

    def no_network(*args, **kwargs):
        downloads.append(args)
        raise AssertionError(f"network reached: yf.download{args}")

    monkeypatch.setattr(serve.yf, "download", no_network)
    # Every ticker is a current member without a model unless a test says otherwise.
    def no_model(ticker):
        raise ModelNotFound(f"nothing mapped to {ticker}")

    monkeypatch.setattr(serve, "load_model_for", no_model)
    monkeypatch.setattr(serve, "model_cache", {})
    monkeypatch.setattr(serve, "refresh_daily_cache", lambda: None)
    monkeypatch.setattr(serve, "_model_index", {})

    class World:
        pass

    w = World()
    w.uni, w.clock, w.downloads = uni, clock, downloads
    w.client = TestClient(serve.app)
    return w


def _detail(response):
    return response.json()["detail"]


def test_unknown_ticker_is_refused_with_its_own_reason(world):
    for ticker in ("ZZZZ.JK", "W.JK"):
        r = world.client.post("/predict", json={"ticker": ticker})
        assert r.status_code == 404
        assert _detail(r) == UNKNOWN_DETAIL.format(t=ticker)
    assert world.downloads == []


def test_an_ex_member_is_refused_with_the_date_it_left(world):
    r = world.client.post("/predict", json={"ticker": "A.JK"})
    assert r.status_code == 404
    assert _detail(r) == LEFT_DETAIL.format(t="A.JK", d="2026-01-09", e="2026-01-12")
    assert world.downloads == []


def test_request_tickers_are_normalised_before_the_membership_check(world):
    for spelling in ("b", "B", " b.jk ", "B.JK"):
        r = world.client.post("/predict", json={"ticker": spelling})
        assert r.status_code == 404
        assert _detail(r) == NO_MODEL_DETAIL.format(t="B.JK"), spelling
    r = world.client.post("/predict", json={"ticker": "a"})
    assert _detail(r) == LEFT_DETAIL.format(t="A.JK", d="2026-01-09", e="2026-01-12")
    r = world.client.post("/predict/batch", json={"tickers": ["b", "a.jk"]})
    assert r.status_code == 404
    assert _detail(r) == LEFT_DETAIL.format(t="A.JK", d="2026-01-09", e="2026-01-12")
    assert world.downloads == []


def test_an_announced_entrant_is_refused_until_its_start_date(world):
    r = world.client.post("/predict", json={"ticker": "E.JK"})
    assert r.status_code == 404
    assert _detail(r) == JOINS_DETAIL.format(t="E.JK", d="2026-03-02")
    assert world.downloads == []


def test_a_current_member_without_a_model_says_so(world):
    r = world.client.post("/predict", json={"ticker": "B.JK"})
    assert r.status_code == 404
    assert _detail(r) == NO_MODEL_DETAIL.format(t="B.JK")


def test_the_model_warning_is_still_logged_server_side(world, caplog):
    with caplog.at_level(logging.WARNING):
        world.client.post("/predict", json={"ticker": "B.JK"})
    assert any("No model mapped to B.JK" in r.getMessage() for r in caplog.records)


def test_the_switch_happens_on_the_effective_day_without_a_restart(world):
    world.clock.today = date(2026, 1, 9)
    before = world.client.post("/predict", json={"ticker": "D.JK"})
    assert _detail(before) == JOINS_DETAIL.format(t="D.JK", d="2026-01-12")

    world.clock.today = date(2026, 1, 12)
    after = world.client.post("/predict", json={"ticker": "D.JK"})
    assert _detail(after) == NO_MODEL_DETAIL.format(t="D.JK")

    # And the leaver goes the other way across the same boundary.
    still = world.client.post("/predict", json={"ticker": "A.JK"})
    assert _detail(still) == LEFT_DETAIL.format(t="A.JK", d="2026-01-09", e="2026-01-12")
    world.clock.today = date(2026, 1, 9)
    assert _detail(world.client.post("/predict", json={"ticker": "A.JK"})) == \
        NO_MODEL_DETAIL.format(t="A.JK")


def test_tickers_lists_current_members(world):
    body = world.client.get("/tickers").json()
    assert body == {"tickers": ["B.JK", "C.JK", "D.JK"], "count": 3}
    world.clock.today = date(2026, 3, 2)
    body = world.client.get("/tickers").json()
    assert body == {"tickers": ["B.JK", "D.JK", "E.JK"], "count": 3}


def test_batch_with_an_ex_member_returns_404_naming_it(world):
    r = world.client.post("/predict/batch", json={"tickers": ["B.JK", "A.JK"]})
    assert r.status_code == 404
    assert _detail(r) == LEFT_DETAIL.format(t="A.JK", d="2026-01-09", e="2026-01-12")
    # A servable ticker listed before the refused one: the batch is refused up
    # front, so nothing at all reaches the network.
    assert world.downloads == []


def test_batch_names_the_first_refused_ticker_in_request_order(world):
    r = world.client.post(
        "/predict/batch", json={"tickers": ["B.JK", "W.JK", "A.JK"]}
    )
    assert r.status_code == 404
    assert _detail(r) == UNKNOWN_DETAIL.format(t="W.JK")
    assert world.downloads == []


def test_batch_with_a_member_lacking_a_model_returns_the_no_model_404(
    world, monkeypatch
):
    import numpy as np
    import pandas as pd

    async def inline(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    price = np.arange(60.0) + 100.0
    frame = pd.DataFrame(
        {"Open": price, "High": price + 0.5, "Low": price - 0.5, "Close": price,
         "Volume": np.full(60, 1_000_000.0)},
        index=pd.bdate_range("2024-01-01", periods=60),
    )
    monkeypatch.setattr(serve.asyncio, "to_thread", inline)
    monkeypatch.setattr(serve.yf, "download", lambda *a, **k: frame.copy())
    monkeypatch.setattr(serve, "get_fundamentals", lambda t: ({}, True, None))
    monkeypatch.setattr(
        serve, "build_inference_features",
        lambda df, ticker, fundamentals: pd.DataFrame([{"rsi": 0.5}]),
    )
    r = world.client.post("/predict/batch", json={"tickers": ["B.JK"]})
    assert r.status_code == 404
    assert _detail(r) == NO_MODEL_DETAIL.format(t="B.JK")


def test_cache_coverage_with_no_current_members_does_not_divide_by_zero(
    world, tmp_path, monkeypatch
):
    monkeypatch.setattr(serve, "PRED_CACHE_DB", str(tmp_path / "empty.db"))
    world.clock.today = date(2025, 1, 1)
    status = world.client.get("/cache").json()
    assert status["total_tickers"] == 0
    assert status["coverage"] == "0/0 (0%)"


def test_cache_coverage_is_over_current_members(world, tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "PRED_CACHE_DB", str(tmp_path / "cov.db"))
    status = world.client.get("/cache").json()
    assert status["total_tickers"] == 3
    assert status["coverage"].startswith("0/3")


def test_startup_warns_about_members_without_models_and_stale_reviews(
    world, monkeypatch, caplog
):
    monkeypatch.setattr(serve, "load_model_index", lambda: {"B.JK": "folder"})
    monkeypatch.setattr(serve, "_warmup_model_cache", lambda: asyncio.sleep(0))
    monkeypatch.setattr(serve, "_warmup_prediction_cache", lambda: asyncio.sleep(0))
    world.clock.today = date(2026, 6, 1)
    stale = world.uni.review_staleness(date(2026, 6, 1))
    assert stale, "the synthetic universe must be stale on this date"

    async def run():
        await serve.startup_load_index()
        await asyncio.sleep(0)

    with caplog.at_level(logging.WARNING):
        asyncio.run(run())

    warnings_ = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    missing = [m for m in warnings_ if "no trained model" in m]
    assert len(missing) == 1, warnings_
    assert "D.JK" in missing[0] and "E.JK" in missing[0] and "B.JK" not in missing[0]
    assert "2" in missing[0]
    stale_msgs = [m for m in warnings_ if "review" in m.lower()]
    assert len(stale_msgs) == 1, warnings_
    for day in stale:
        assert day.isoformat() in stale_msgs[0]


def test_a_healthy_startup_logs_neither_warning(world, monkeypatch, caplog):
    monkeypatch.setattr(
        serve, "load_model_index",
        lambda: {"B.JK": "f", "C.JK": "f", "D.JK": "f"},
    )
    monkeypatch.setattr(serve, "_warmup_model_cache", lambda: asyncio.sleep(0))
    monkeypatch.setattr(serve, "_warmup_prediction_cache", lambda: asyncio.sleep(0))

    async def run():
        await serve.startup_load_index()
        await asyncio.sleep(0)

    with caplog.at_level(logging.WARNING):
        asyncio.run(run())
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


def test_model_warmup_takes_the_first_ten_current_members_in_the_index(
    world, monkeypatch
):
    # A.JK is in the index but left; it must not be warmed.
    monkeypatch.setattr(
        serve, "_model_index", {"A.JK": "f", "B.JK": "f", "D.JK": "f", "E.JK": "f"}
    )
    loaded = []
    monkeypatch.setattr(serve, "load_model_for", lambda t: loaded.append(t) or (t, []))
    asyncio.run(serve._warmup_model_cache())
    assert loaded == ["B.JK", "D.JK"]


def test_prediction_warmup_keeps_its_priority_list_filtered_to_current_members(
    world, monkeypatch
):
    monkeypatch.setattr(
        serve, "PREDICTION_WARMUP_PRIORITY", ["A.JK", "B.JK", "E.JK", "D.JK"]
    )
    seen = []

    def fake_best(ticker):
        seen.append(ticker)
        raise ModelNotFound(ticker)

    monkeypatch.setattr(serve, "load_best_model", fake_best)
    asyncio.run(serve._warmup_prediction_cache())
    assert seen == ["B.JK", "D.JK"]


def _metric(text, name):
    """The value of an unlabelled sample ``name`` in a Prometheus exposition."""
    for line in text.splitlines():
        if line.startswith(name + " "):
            return float(line.split()[1])
    raise AssertionError(f"{name} not exposed")


def test_metrics_expose_the_cache_figures_cache_reports(world, tmp_path, monkeypatch):
    """The provisioned dashboard reads cache coverage from Prometheus, not /cache.

    Grafana has only a Prometheus datasource, so the three cache panels need the
    figures as gauges.  They are computed at scrape time from the same query as
    ``/cache``, so the two can never disagree: two tickers cached today (B twice,
    under two schemas), one stale row from yesterday, three current members.
    """
    monkeypatch.setattr(serve, "PRED_CACHE_DB", str(tmp_path / "metrics.db"))
    # The world's frozen WIB day (2026-01-12), never the wall clock: the cache's
    # day is the WIB date membership uses, so a run across midnight cannot split
    # the rows written here from the count read below.
    today = str(world.clock())
    conn = serve._get_cache_conn()
    rows = [
        ("B.JK", serve.CACHE_WINDOW_DEFAULT, "s1", today, "{}"),
        ("B.JK", serve.CACHE_WINDOW_DEFAULT, "s2", today, "{}"),
        ("D.JK", serve.CACHE_WINDOW_DEFAULT, "s1", today, "{}"),
        ("E.JK", serve.CACHE_WINDOW_DEFAULT, "s1", "2000-01-01", "{}"),
    ]
    conn.executemany("INSERT INTO cache VALUES (?,?,?,?,?)", rows)
    conn.commit()
    conn.close()

    status = world.client.get("/cache").json()
    text = world.client.get("/metrics").text

    assert status["cached_today"] == 2
    assert _metric(text, "prediction_cache_tickers_today") == status["cached_today"]
    assert _metric(text, "prediction_cache_entries") == status["total_cached"] == 4
    assert _metric(text, "lq45_current_members") == status["total_tickers"] == 3


def test_registering_the_cache_collector_runs_no_query(monkeypatch):
    """``REGISTRY.register`` at ``import serve`` must not open the cache database.

    A collector without ``describe()`` is collected once at registration by an
    auto-describing registry (the global ``REGISTRY`` is one), which ran
    ``_cache_counts`` -- creating ``data/prediction_cache.db`` and loading the
    universe -- as a side effect of importing the module.
    """
    from prometheus_client import CollectorRegistry

    calls = []
    monkeypatch.setattr(serve, "_cache_counts", lambda: calls.append(1) or (0, 0, 0))
    registry = CollectorRegistry(auto_describe=True)
    registry.register(serve._CacheCollector())
    assert calls == []
    names = {m.name for m in registry.collect()}
    assert {"prediction_cache_tickers_today", "prediction_cache_entries",
            "lq45_current_members"} <= names
    assert calls == [1]


def _samples(text, name):
    """``[(labels, value)]`` for every sample of ``name`` in a Prometheus exposition."""
    import re
    out = []
    for line in text.splitlines():
        m = re.match(rf"^{name}\{{(.*)\}} (\S+)$", line)
        if m:
            labels = dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))
            out.append((labels, float(m.group(2))))
    return out


def _response(ticker, p_up, p_adj, signal, adjusted, sentiment=0.0, degraded=()):
    return serve.PredictResponse(
        ticker=ticker, prediction=int(signal == "BUY"), probability_up=p_up,
        signal=signal, sentiment_score=sentiment, probability_adjusted=p_adj,
        signal_adjusted=adjusted, degraded=list(degraded))


def test_metrics_carry_each_members_latest_signal(world, tmp_path, monkeypatch):
    """A reader of the dashboard needs *which* stock is BUY and how strongly.

    The request counters only say how many BUY answers were served.  Each
    prediction is stored per ticker (the latest wins, and it survives a restart
    because it lives in the cache database) and exposed as gauges labelled with
    the ticker, its name and sector, the final and model signals and the degraded
    components.  Ex-members are left out: a stock that left LQ45 has no signal.
    """
    monkeypatch.setattr(serve, "PRED_CACHE_DB", str(tmp_path / "signals.db"))
    serve._record_signal(_response("B.JK", 0.61, 0.58, "BUY", "BUY"))
    serve._record_signal(_response("B.JK", 0.71, 0.66, "BUY", "BUY", 0.4))   # replaces
    serve._record_signal(_response("D.JK", 0.48, 0.52, "SELL", "BUY", 0.3, ["macro"]))
    serve._record_signal(_response("A.JK", 0.90, 0.90, "BUY", "BUY"))       # ex-member

    text = world.client.get("/metrics").text
    final = {s[0]["ticker"]: s for s in _samples(text, "lq45_signal_probability_up")}
    model = {s[0]["ticker"]: s[1] for s in _samples(text, "lq45_signal_model_probability_up")}
    sentiment = {s[0]["ticker"]: s[1] for s in _samples(text, "lq45_signal_sentiment")}
    stamps = {s[0]["ticker"]: s[1] for s in _samples(text, "lq45_signal_timestamp_seconds")}

    assert set(final) == {"B.JK", "D.JK"}
    labels, value = final["B.JK"]
    assert value == 0.66 and model["B.JK"] == 0.71 and sentiment["B.JK"] == 0.4
    assert labels["signal"] == "BUY" and labels["model_signal"] == "BUY"
    assert labels["name"] == world.uni.name_of("B.JK")
    assert labels["sector"] == world.uni.sector_of("B.JK")
    assert labels["degraded"] == "none"
    d_labels, _ = final["D.JK"]
    assert d_labels["signal"] == "BUY" and d_labels["model_signal"] == "SELL"
    assert d_labels["degraded"] == "macro"
    assert set(stamps) == {"B.JK", "D.JK"} and all(v > 1.7e9 for v in stamps.values())


def test_no_stored_signal_means_no_signal_samples(world, tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "PRED_CACHE_DB", str(tmp_path / "empty.db"))
    text = world.client.get("/metrics").text
    assert _samples(text, "lq45_signal_probability_up") == []
    assert _metric(text, "lq45_current_members") == 3
