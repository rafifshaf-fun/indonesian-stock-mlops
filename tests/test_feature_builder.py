"""Task 1.2 — the extracted feature builder must be pure.

``build_features`` is the single feature builder both the training path and the
serving path are meant to share, so it must do no I/O at all: every external
value arrives as a keyword argument.  The test below proves that by replacing
each fetcher the pipeline knows about with a function that raises, and then
calling ``build_features`` directly.
"""


def test_build_features_does_no_io(raw_ohlcv, ihsg_frame, fundamentals_dict, monkeypatch):
    import features.pipeline as p

    def explode(*a, **k):
        raise AssertionError("build_features must not fetch")

    monkeypatch.setattr(p, "fetch_fundamentals", explode)
    monkeypatch.setattr(p, "fetch_news_sentiment", explode)
    monkeypatch.setattr(p, "fetch_idx_fundamentals", explode)
    monkeypatch.setattr(p, "fetch_google_trends", explode)

    out = p.build_features(
        raw_ohlcv, "BBCA.JK",
        fundamentals=fundamentals_dict, usdidr=None, fred_macro=None, bi_rate=None,
        ihsg=ihsg_frame, all_ticker_data={"BBCA.JK": raw_ohlcv["BBCA.JK"].dropna()},
        news_sentiment=0.2, google_trend=0.0, vp_features={}, idx_fundamentals={},
        mode="full", with_target=True,
    )
    assert out is not None and len(out) > 50
    assert "target" in out.columns


# ── Feature builds do not fetch news sentiment (I3, ruling b) ───────────────
#
# No model schema uses ``news_sentiment``; a full build used to fetch one
# current score per ticker and paste it over that ticker's whole history,
# spending newsdata.io's 30-requests-per-15-minutes budget on 83 tickers.

def _no_network(p, monkeypatch, seen):
    import pandas as pd

    def recorded(ticker):
        seen.append(ticker)
        return 0.75

    monkeypatch.setattr(p, "fetch_news_sentiment", recorded)
    monkeypatch.setattr(p, "fetch_idx_fundamentals", lambda ticker: {})
    monkeypatch.setattr(p, "compute_volume_profile_features", lambda ticker: {})
    monkeypatch.setattr(p, "fetch_fundamentals", lambda ticker: {})
    monkeypatch.setattr(p, "fetch_usdidr", lambda start, end: pd.DataFrame())
    monkeypatch.setattr(p, "fetch_fred_macro", lambda start, end: pd.DataFrame())
    monkeypatch.setattr(p, "fetch_bi_rate", lambda start, end: pd.Series(dtype=float))
    monkeypatch.setitem(p.FEATURE_FLAGS, "market_context", False)
    monkeypatch.setitem(p.FEATURE_FLAGS, "google_trends", False)
    monkeypatch.setitem(p.FEATURE_FLAGS, "news_sentiment", True)


def test_a_full_training_build_does_not_fetch_news_sentiment(
        raw_ohlcv, fundamentals_dict, monkeypatch):
    import features.pipeline as p

    seen = []
    _no_network(p, monkeypatch, seen)
    out = p.engineer_features_for_ticker(
        raw_ohlcv, "BBCA.JK", fundamentals_dict,
        usdidr=None, fred_macro=None, bi_rate=None, ihsg=None, mode="full",
    )
    assert seen == []
    assert (out["news_sentiment"] == 0.0).all()


def test_build_feature_set_says_once_that_sentiment_is_not_fetched(
        raw_ohlcv, monkeypatch, tmp_path, caplog):
    import logging

    import features.pipeline as p

    seen = []
    _no_network(p, monkeypatch, seen)
    raw_path = tmp_path / "stocks.csv"
    raw_ohlcv.to_csv(raw_path)
    out_path = tmp_path / "features.parquet"
    with caplog.at_level(logging.INFO):
        p.build_feature_set(str(raw_path), str(out_path), list(raw_ohlcv.columns.levels[0]),
                            mode="full")
    notes = [r.getMessage() for r in caplog.records
             if "news_sentiment is not fetched" in r.getMessage()]
    assert len(notes) == 1, notes
    assert seen == []
