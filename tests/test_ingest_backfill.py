"""ingest.fetch_and_update backfills tickers new to the CSV; main() fetches every listed ticker."""
import logging
import pathlib

import pandas as pd
import pytest

import ingest
from universe import get_universe

FIELDS = ["Open", "High", "Low", "Close", "Volume"]


def _frame(tickers, dates):
    idx = pd.DatetimeIndex(dates, name="Date")
    cols = pd.MultiIndex.from_product([tickers, FIELDS], names=["Ticker", "Price"])
    return pd.DataFrame(100.0, index=idx, columns=cols)


class FakeDownload:
    """Stands in for yf.download; records each call and serves a group_by='ticker' frame."""

    def __init__(self, serve):
        self.serve = serve  # ticker -> DatetimeIndex (empty = nothing returned)
        self.calls = []

    def __call__(self, tickers, start=None, end=None, **kwargs):
        tickers = [tickers] if isinstance(tickers, str) else list(tickers)
        self.calls.append({"tickers": tickers, "start": start})
        parts = [_frame([t], self.serve[t]) for t in tickers if len(self.serve.get(t, [])) > 0]
        if not parts:
            return pd.DataFrame()
        return pd.concat(parts, axis=1)


@pytest.fixture
def csv_path(tmp_path):
    path = tmp_path / "stocks.csv"
    _frame(["AAAA.JK"], pd.bdate_range("2026-11-16", "2026-11-20")).to_csv(path)
    return str(path)


def _read(path):
    return pd.read_csv(path, header=[0, 1], index_col=0, parse_dates=True)


def test_a_new_ticker_is_backfilled_from_the_global_start(monkeypatch, csv_path):
    fake = FakeDownload({
        "AAAA.JK": pd.bdate_range("2026-11-20", "2026-11-24"),
        "BBBB.JK": pd.bdate_range("2020-01-02", "2026-11-24"),
    })
    monkeypatch.setattr(ingest.yf, "download", fake)

    ingest.fetch_and_update(["AAAA.JK", "BBBB.JK"], csv_path)

    by_ticker = {tuple(c["tickers"]): c["start"] for c in fake.calls}
    assert by_ticker[("BBBB.JK",)] == ingest.GLOBAL_START_DATE
    assert by_ticker[("AAAA.JK",)] == "2026-11-20"
    saved = _read(csv_path)
    assert {c[0] for c in saved.columns} == {"AAAA.JK", "BBBB.JK"}
    assert saved["BBBB.JK"]["Close"].dropna().index.min() < pd.Timestamp("2020-01-10")
    # the existing ticker keeps its rows and gains the incremental ones
    assert saved["AAAA.JK"]["Close"].dropna().index.min() == pd.Timestamp("2026-11-16")
    assert saved["AAAA.JK"]["Close"].dropna().index.max() == pd.Timestamp("2026-11-24")
    assert saved.index.is_unique and saved.index.is_monotonic_increasing


def test_an_empty_download_for_a_new_ticker_keeps_the_file(monkeypatch, csv_path, caplog):
    fake = FakeDownload({
        "AAAA.JK": pd.bdate_range("2026-11-20", "2026-11-24"),
        "BBBB.JK": pd.DatetimeIndex([]),
    })
    monkeypatch.setattr(ingest.yf, "download", fake)

    with caplog.at_level(logging.WARNING):
        ingest.fetch_and_update(["AAAA.JK", "BBBB.JK"], csv_path)

    saved = _read(csv_path)
    assert {c[0] for c in saved.columns} == {"AAAA.JK"}
    assert saved["AAAA.JK"]["Close"].dropna().index.min() == pd.Timestamp("2026-11-16")
    warned = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("BBBB.JK" in r.getMessage() for r in warned)


def test_a_new_ticker_missing_from_a_non_empty_frame_is_warned(monkeypatch, csv_path, caplog):
    fake = FakeDownload({
        "AAAA.JK": pd.bdate_range("2026-11-20", "2026-11-24"),
        "BBBB.JK": pd.bdate_range("2020-01-02", "2026-11-24"),
    })
    fake.serve["CCCC.JK"] = pd.DatetimeIndex([])
    monkeypatch.setattr(ingest.yf, "download", fake)

    with caplog.at_level(logging.WARNING):
        ingest.fetch_and_update(["AAAA.JK", "BBBB.JK", "CCCC.JK"], csv_path)

    saved = _read(csv_path)
    assert {c[0] for c in saved.columns} == {"AAAA.JK", "BBBB.JK"}
    msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("CCCC.JK" in m for m in msgs)
    assert not any("BBBB.JK" in m for m in msgs)


def test_a_missing_file_downloads_every_ticker_from_the_global_start(monkeypatch, tmp_path):
    fake = FakeDownload({
        "AAAA.JK": pd.bdate_range("2020-01-02", "2020-02-28"),
        "BBBB.JK": pd.bdate_range("2020-01-02", "2020-02-28"),
    })
    monkeypatch.setattr(ingest.yf, "download", fake)
    path = str(tmp_path / "sub" / "stocks.csv")

    ingest.fetch_and_update(["AAAA.JK", "BBBB.JK"], path)

    assert [c["start"] for c in fake.calls] == [ingest.GLOBAL_START_DATE]
    assert {c[0] for c in _read(path).columns} == {"AAAA.JK", "BBBB.JK"}


def test_ingest_main_fetches_every_ticker_ever_listed(monkeypatch):
    seen = {}
    monkeypatch.setattr(ingest, "fetch_and_update",
                        lambda tickers, path: seen.update(tickers=list(tickers), path=path))
    monkeypatch.setattr(ingest, "fetch_ihsg_index", lambda: None)

    ingest.main()

    uni = get_universe()
    assert seen["tickers"] == uni.all_tickers()
    assert set(uni.all_tickers()) > set(uni.current_members())  # ex-members included
    assert seen["path"] == ingest.DATA_PATH


def test_ingest_source_is_ascii_only():
    src = pathlib.Path(ingest.__file__).read_text(encoding="utf-8")
    bad = sorted({ch for ch in src if ord(ch) > 127})
    assert not bad, f"non-ASCII characters in src/ingest.py: {bad}"
