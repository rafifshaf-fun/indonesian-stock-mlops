"""``scripts/daily_signals.py``: start the stack, refresh prices, print today's signals.

The script is loaded by path (``scripts/`` is not on ``pythonpath``).  Every outside
effect — Docker, the API, ingest, the clock — is injected, so these tests never touch
the network, Docker or the real ``data/``.
"""
import csv
import importlib.util
import pathlib
import sys
from datetime import datetime

import pytest

from market_calendar import WIB

SCRIPT = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "daily_signals.py"


def _load():
    spec = importlib.util.spec_from_file_location("_daily_signals", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ds = _load()


def at(y, m, d, hh, mm):
    return datetime(y, m, d, hh, mm, tzinfo=WIB)


# 2026-12-10 is a Thursday and a trading day; 2026-12-12 is a Saturday.
@pytest.mark.parametrize("now, kind", [
    (at(2026, 12, 10, 7, 30), "before_open"),
    (at(2026, 12, 10, 10, 0), "in_session"),
    (at(2026, 12, 10, 12, 30), "in_session"),   # lunch break: today's bar is still open
    (at(2026, 12, 10, 15, 0), "in_session"),
    (at(2026, 12, 10, 16, 30), "after_close"),
    (at(2026, 12, 12, 10, 0), "non_trading"),
])
def test_timing_says_which_close_the_signals_are_built_on(now, kind):
    assert ds.timing(now)[0] == kind


def test_a_run_during_the_session_is_flagged_not_hidden():
    kind, message = ds.timing(at(2026, 12, 10, 10, 0))
    assert kind == "in_session"
    assert "unfinished" in message


class FakeDocker:
    """``docker info`` fails until Docker Desktop has been started and polled twice."""

    def __init__(self, up=False, comes_up_after=2):
        self.up, self.started, self.polls = up, 0, 0
        self.comes_up_after = comes_up_after

    def daemon_up(self):
        if self.started:
            self.polls += 1
            if self.polls >= self.comes_up_after:
                self.up = True
        return self.up

    def start_desktop(self):
        self.started += 1


def test_docker_already_running_is_left_alone():
    docker = FakeDocker(up=True)
    assert ds.ensure_docker(docker.daemon_up, docker.start_desktop,
                            sleep=lambda s: None, timeout=10) is True
    assert docker.started == 0


def test_docker_is_started_and_waited_for():
    docker = FakeDocker(up=False, comes_up_after=3)
    assert ds.ensure_docker(docker.daemon_up, docker.start_desktop,
                            sleep=lambda s: None, timeout=60, poll=5) is True
    assert docker.started == 1


def test_docker_that_never_comes_up_is_reported():
    docker = FakeDocker(up=False, comes_up_after=10 ** 6)
    assert ds.ensure_docker(docker.daemon_up, docker.start_desktop,
                            sleep=lambda s: None, timeout=20, poll=5) is False


def test_signals_file_keeps_errors_and_degraded_components(tmp_path):
    results = [
        {"ticker": "BBRI.JK", "signal": "BUY", "probability_up": 0.557,
         "sentiment_score": 0.0, "probability_adjusted": 0.557, "signal_adjusted": "BUY",
         "degraded": ["sentiment", "macro"]},
        {"ticker": "GOTO.JK", "error": "HTTP 404: GOTO.JK is an LQ45 member but has no "
                                       "trained model yet"},
    ]
    path = ds.write_signals(results, tmp_path, at(2026, 12, 10, 16, 30))

    assert path.name == "signals-2026-12-10-1630.csv"
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["ticker"] == "BBRI.JK"
    assert rows[0]["signal_adjusted"] == "BUY"
    assert rows[0]["degraded"] == "sentiment;macro"
    assert rows[1]["error"].startswith("HTTP 404")
    assert rows[1]["signal_adjusted"] == ""


def test_the_printed_table_is_ascii_and_names_every_ticker():
    results = [
        {"ticker": "BBRI.JK", "signal": "BUY", "probability_up": 0.557,
         "sentiment_score": 0.0, "probability_adjusted": 0.557, "signal_adjusted": "BUY",
         "degraded": ["sentiment"]},
        {"ticker": "GOTO.JK", "error": "HTTP 502"},
    ]
    text = ds.format_table(results)
    assert text.isascii()
    assert "BBRI.JK" in text and "GOTO.JK" in text
    assert "ERROR" in text and "sentiment" in text


class Steps:
    """Records the order of the outside effects ``run`` performs."""

    def __init__(self, ingest_ok=True, api_up=True, docker_ok=True):
        self.calls = []
        self.ingest_ok, self.api_up, self.docker_ok = ingest_ok, api_up, docker_ok

    def ensure_docker(self):
        self.calls.append("docker")
        return self.docker_ok

    def refresh_stack(self):
        self.calls.append("refresh")
        return True

    def wait_for_api(self):
        self.calls.append("api")
        return self.api_up

    def ingest(self):
        self.calls.append("ingest")
        return self.ingest_ok

    def predict(self, tickers):
        self.calls.append("predict")
        return [{"ticker": t, "signal": "SELL", "probability_up": 0.4,
                 "sentiment_score": 0.0, "probability_adjusted": 0.4,
                 "signal_adjusted": "SELL", "degraded": []} for t in tickers]


def test_prices_are_fetched_before_the_api_is_restarted_and_asked(tmp_path, capsys):
    steps = Steps()
    rc = ds.run(steps, ["BBRI.JK", "TLKM.JK"], tmp_path, now=at(2026, 12, 10, 16, 30))
    assert rc == 0
    assert steps.calls == ["docker", "ingest", "refresh", "api", "predict"]
    assert len(list(tmp_path.glob("signals-*.csv"))) == 1


def test_a_failed_ingest_is_reported_and_the_run_continues(tmp_path, capsys):
    steps = Steps(ingest_ok=False)
    rc = ds.run(steps, ["BBRI.JK"], tmp_path, now=at(2026, 12, 10, 16, 30))
    out = capsys.readouterr().out
    assert rc == 0
    assert "[WARN]" in out and "ingest" in out
    assert "predict" in steps.calls


def test_no_docker_means_no_signals(tmp_path, capsys):
    steps = Steps(docker_ok=False)
    rc = ds.run(steps, ["BBRI.JK"], tmp_path, now=at(2026, 12, 10, 16, 30))
    assert rc == 1
    assert "predict" not in steps.calls
    assert not list(tmp_path.glob("signals-*.csv"))


def test_an_api_that_never_answers_means_no_signals(tmp_path, capsys):
    steps = Steps(api_up=False)
    rc = ds.run(steps, ["BBRI.JK"], tmp_path, now=at(2026, 12, 10, 16, 30))
    assert rc == 1
    assert "predict" not in steps.calls


def test_any_ticker_error_makes_the_exit_code_nonzero(tmp_path):
    steps = Steps()
    steps.predict = lambda tickers: [{"ticker": "BBRI.JK", "error": "HTTP 502"}]
    assert ds.run(steps, ["BBRI.JK"], tmp_path, now=at(2026, 12, 10, 16, 30)) == 2


def test_todays_cached_rows_are_cleared_and_older_days_kept(tmp_path):
    """The API pre-builds rows at startup from the prices it has then and keeps them all day.

    A run must rebuild today's rows from the prices it just fetched, so today's
    entries go; other days' entries are history and stay.
    """
    import sqlite3

    db = tmp_path / "prediction_cache.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE cache (ticker TEXT, window TEXT, schema_hash TEXT, "
                     "date TEXT, features TEXT)")
        conn.executemany("INSERT INTO cache VALUES (?, '1d', 'h', ?, '{}')",
                         [("BBRI.JK", "2026-12-10"), ("TLKM.JK", "2026-12-10"),
                          ("BBRI.JK", "2026-12-09")])
    conn.close()

    assert ds.clear_cached_rows(db, at(2026, 12, 10, 16, 30).date()) == 2
    conn = sqlite3.connect(db)
    left = conn.execute("SELECT ticker, date FROM cache").fetchall()
    conn.close()
    assert left == [("BBRI.JK", "2026-12-09")]


def test_a_missing_cache_is_nothing_to_clear(tmp_path):
    assert ds.clear_cached_rows(tmp_path / "absent.db", at(2026, 12, 10, 16, 30).date()) == 0
