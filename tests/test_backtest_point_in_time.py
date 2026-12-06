"""The backtest trades a ticker only on the days it was an LQ45 member (Task 9).

A synthetic universe in ``tmp_path`` (``index_size=2``) and synthetic price
frames with a stub model; nothing here reads ``mlruns/`` or the real features.
``backtest.get_universe`` is patched where ``backtest`` looks it up.

The universe, on its own calendar:

* ``Y.JK`` is a member throughout.
* ``X.JK`` leaves after 2025-06-30, sits out July and August, and rejoins on
  2025-09-01.
* ``Z.JK`` holds X's seat from 2025-07-01 to 2025-08-29.
* ``W.JK`` is listed in ``securities.csv`` but has never been a member.

The file's earliest verified date is its baseline review, 2025-01-02.
"""
import logging
import warnings
from datetime import date

import numpy as np
import pandas as pd
import pytest

from .test_universe import make_universe

# mlflow -> opentelemetry still calls a removed importlib.metadata interface; the
# suite escalates warnings, so the import is scoped to that one upstream message
# (the arrangement tests/test_holdout_evaluation.py documents).
with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message="SelectableGroups dict interface is deprecated",
        category=DeprecationWarning,
    )
    import backtest

SECURITIES = [
    ("X.JK", "Xray", "banking"),
    ("Y.JK", "Yankee", "banking"),
    ("Z.JK", "Zulu", "consumer"),
    ("W.JK", "Whiskey", "telco"),
]
SPELLS = [
    ("X.JK", "2025-01-02", "2025-06-30", "IDX-1"),
    ("Y.JK", "2025-01-02", "", "IDX-1"),
    ("Z.JK", "2025-07-01", "2025-08-29", "IDX-2"),
    ("X.JK", "2025-09-01", "", "IDX-3"),
]
REVIEWS = [
    ("2025-01-02", "2024-12-20", "IDX-1", ""),
    ("2025-07-01", "2025-06-20", "IDX-2", "-X +Z"),
    ("2025-09-01", "2025-08-22", "IDX-3", "-Z +X"),
]

EARLIEST_VERIFIED = "2025-01-02"
LAST_MEMBER_DAY_X = pd.Timestamp("2025-06-30")
X_REJOINS = pd.Timestamp("2025-09-01")
Z_JOINS = pd.Timestamp("2025-07-01")
Z_LAST_DAY = pd.Timestamp("2025-08-29")

SKIP_REASON = "not an LQ45 member at any point in the window"
PREFIX = "SURVIVORSHIP-BIASED:"


@pytest.fixture
def universe(tmp_path, monkeypatch):
    u = make_universe(
        tmp_path, securities=SECURITIES, spells=SPELLS, reviews=REVIEWS, index_size=2
    )
    monkeypatch.setattr(backtest, "get_universe", lambda: u)
    return u


class _AlwaysBuy:
    """A fake estimator that always says BUY, and records the rows it sees."""

    def __init__(self) -> None:
        self.rows_seen = 0

    def predict_proba(self, frame):
        self.rows_seen += len(frame)
        return np.array([[0.4, 0.6]] * len(frame))


@pytest.fixture
def model(monkeypatch):
    stub = _AlwaysBuy()
    monkeypatch.setattr(backtest, "_model_cache", {})
    monkeypatch.setattr(backtest, "load_model_for", lambda ticker: (stub, ["Close"]))
    return stub


def _frame(ticker: str, start: str = "2025-05-01", periods: int = 120) -> pd.DataFrame:
    """One ticker's business-day frame with a rising Close."""
    index = pd.bdate_range(start, periods=periods)
    close = np.linspace(100.0, 160.0, periods)
    return pd.DataFrame({"Close": close, "ticker": ticker, "target": 0}, index=index)


def _equity(result) -> pd.Series:
    return pd.Series(result["equity_curve"])


class _FakeMlflow:
    """Records what ``run_backtest`` logs, and never touches a store."""

    def __init__(self) -> None:
        self.params: dict = {}
        self.params_by_run: dict[str, dict] = {}
        self.metrics: dict = {}
        self.runs: list[str] = []

    def set_experiment(self, name):
        self.experiment = name

    def start_run(self, run_name=None, **kwargs):
        self.runs.append(run_name)
        self.params_by_run.setdefault(run_name, {})
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def log_params(self, params):
        self.params.update(params)
        self.params_by_run[self.runs[-1]].update(params)

    def log_metrics(self, metrics):
        self.metrics.update(metrics)

    def log_artifact(self, path):
        pass


def _isolate_run(monkeypatch, tmp_path, frame):
    """Point ``run_backtest`` at ``frame`` and a fake MLflow."""
    monkeypatch.setattr(
        backtest, "load_eval_frame",
        lambda start=None, end=None: backtest.filter_eval_window(frame, start, end),
    )
    fake = _FakeMlflow()
    monkeypatch.setattr(backtest, "mlflow", fake)
    monkeypatch.chdir(tmp_path)
    return fake


# ═══════════════════════════════════════════════════════════════════════════════
# backtest_ticker: the per-day membership mask
# ═══════════════════════════════════════════════════════════════════════════════

def test_no_position_is_held_on_non_member_days(universe, model):
    """Z is a member only 2025-07-01..2025-08-29; the model says BUY every day."""
    frame = _frame("Z.JK")

    result = backtest.backtest_ticker("Z.JK", frame)

    assert result is not None
    dates = frame.index
    equity = _equity(result)
    initial = result["metrics"]["initial_capital"]
    before = (dates < Z_JOINS)
    after = (dates > Z_LAST_DAY)
    assert (equity[before] == initial).all(), "capital moved before Z was a member"
    # After the exit the account is all cash: the equity is flat.
    assert equity[after].nunique() == 1, "a position was held after Z left the index"

    trade_dates = [pd.Timestamp(t["date"]) for t in result["trades"]]
    assert trade_dates, "Z never traded during its spell"
    assert all(Z_JOINS <= d <= Z_LAST_DAY for d in trade_dates)
    assert result["trades"][0]["type"] == "BUY"
    assert pd.Timestamp(result["trades"][0]["date"]) == Z_JOINS


def test_an_open_position_is_closed_at_the_last_member_close(universe, model):
    """X holds a position into its last member day; it is sold at that close."""
    frame = _frame("X.JK")
    slippage = 10

    result = backtest.backtest_ticker("X.JK", frame, slippage_bps=slippage)

    trades = result["trades"]
    exit_trade = [t for t in trades if pd.Timestamp(t["date"]) == LAST_MEMBER_DAY_X]
    assert len(exit_trade) == 1, f"no single exit on {LAST_MEMBER_DAY_X.date()}: {trades}"
    exit_trade = exit_trade[0]
    assert exit_trade["type"].startswith("SELL")
    close = frame.loc[LAST_MEMBER_DAY_X, "Close"]
    assert exit_trade["price"] == pytest.approx(close)
    proceeds = exit_trade["shares"] * close
    assert exit_trade["cost"] == pytest.approx(
        backtest.costs_for(proceeds, side="sell", slippage_bps=slippage)
    )

    # Nothing happens while X is out of the index, and it trades again on rejoining.
    out = [t for t in trades
           if LAST_MEMBER_DAY_X < pd.Timestamp(t["date"]) < X_REJOINS]
    assert out == []
    rejoin = [t for t in trades if pd.Timestamp(t["date"]) == X_REJOINS]
    assert rejoin and rejoin[0]["type"] == "BUY"

    gap = (frame.index > LAST_MEMBER_DAY_X) & (frame.index < X_REJOINS)
    assert _equity(result)[gap].nunique() == 1, "capital moved while X was not a member"

    expected_member_days = int(((frame.index <= LAST_MEMBER_DAY_X)
                                | (frame.index >= X_REJOINS)).sum())
    assert result["metrics"]["member_days"] == expected_member_days


def test_a_ticker_never_a_member_in_the_window_is_skipped_with_its_reason(universe, model):
    reasons: dict[str, str] = {}

    # W has never been a member; Z was one, but only before this window.
    never = backtest.backtest_ticker("W.JK", _frame("W.JK"), skip_reasons=reasons)
    before = backtest.backtest_ticker(
        "Z.JK", _frame("Z.JK", start="2025-09-01"), skip_reasons=reasons
    )

    assert never is None and before is None
    assert reasons == {"W.JK": SKIP_REASON, "Z.JK": SKIP_REASON}


@pytest.mark.parametrize("bad_close", [np.nan, 0.0])
def test_an_unusable_last_member_close_exits_at_the_last_usable_member_close(
    universe, model, bad_close
):
    """No usable close on 2025-06-30: the exit uses the last usable member-day
    close instead, so the position still never survives into July."""
    frame = _frame("X.JK")
    frame.loc[LAST_MEMBER_DAY_X, "Close"] = bad_close
    member_rows = frame.index[frame.index < LAST_MEMBER_DAY_X]
    last_usable = member_rows[-1]

    result = backtest.backtest_ticker("X.JK", frame)

    trades = result["trades"]
    exits = [t for t in trades if t["type"] == "SELL (membership exit)"]
    assert len(exits) == 1, trades
    assert exits[0]["price"] == pytest.approx(frame.loc[last_usable, "Close"])
    assert pd.Timestamp(exits[0]["date"]) == last_usable
    assert not [t for t in trades
                if LAST_MEMBER_DAY_X <= pd.Timestamp(t["date"]) < X_REJOINS], (
        "a position survived past the last member day"
    )
    gap = (frame.index >= LAST_MEMBER_DAY_X) & (frame.index < X_REJOINS)
    equity = _equity(result)[gap]
    assert equity.notna().all() and equity.nunique() == 1


def test_buy_and_hold_for_an_always_member_is_the_window_change(universe, model):
    frame = _frame("Y.JK")

    result = backtest.backtest_ticker("Y.JK", frame)

    close = frame["Close"]
    assert result["metrics"]["buy_hold_return_pct"] == pytest.approx(
        round((close.iloc[-1] / close.iloc[0] - 1) * 100, 2)
    )


def test_buy_and_hold_spans_member_days_only(universe, model):
    """X is held 2025-05-01..06-30, then 09-01..the end; the gap is in cash."""
    frame = _frame("X.JK")
    close = frame["Close"]
    first = close[close.index <= LAST_MEMBER_DAY_X]
    second = close[close.index >= X_REJOINS]
    expected = ((first.iloc[-1] / first.iloc[0])
                * (second.iloc[-1] / second.iloc[0]) - 1) * 100

    result = backtest.backtest_ticker("X.JK", frame)

    assert result["metrics"]["buy_hold_return_pct"] == pytest.approx(round(expected, 2))
    whole_window = (close.iloc[-1] / close.iloc[0] - 1) * 100
    assert result["metrics"]["buy_hold_return_pct"] < whole_window - 1


# ═══════════════════════════════════════════════════════════════════════════════
# run_backtest: the default universe, the coverage refusal and the headline
# ═══════════════════════════════════════════════════════════════════════════════

def _record_requests(monkeypatch):
    requested: list[str] = []
    real = backtest.backtest_ticker

    def _recording(ticker, *args, **kwargs):
        requested.append(ticker)
        return real(ticker, *args, **kwargs)

    monkeypatch.setattr(backtest, "backtest_ticker", _recording)
    return requested


def test_default_tickers_are_everyone_who_was_a_member_in_the_window(
    universe, model, monkeypatch, tmp_path
):
    frame = pd.concat(
        [_frame(t, periods=160) for t in ("W.JK", "X.JK", "Y.JK", "Z.JK")]
    ).sort_index()
    _isolate_run(monkeypatch, tmp_path, frame)
    requested = _record_requests(monkeypatch)

    results = backtest.run_backtest(start="2025-05-01")

    # The end defaults to the frame's last date; W was never a member.
    assert requested == ["X.JK", "Y.JK", "Z.JK"]
    assert sorted(results["ticker"]) == ["X.JK", "Y.JK", "Z.JK"]

    requested.clear()
    backtest.run_backtest(start="2025-09-01")

    # Z left on 2025-08-29, before this window opens.
    assert requested == ["X.JK", "Y.JK"]


def test_explicit_tickers_are_still_masked_per_day(universe, model, monkeypatch, tmp_path):
    frame = pd.concat([_frame("W.JK"), _frame("Z.JK")]).sort_index()
    _isolate_run(monkeypatch, tmp_path, frame)

    results = backtest.run_backtest(tickers=["W.JK", "Z.JK"], start="2025-05-01")

    assert list(results["ticker"]) == ["Z.JK"]
    assert results.attrs["skipped"] == {"W.JK": SKIP_REASON}
    z = results.iloc[0]
    assert z["member_days"] == int(
        ((frame.index[frame["ticker"] == "Z.JK"] >= Z_JOINS)
         & (frame.index[frame["ticker"] == "Z.JK"] <= Z_LAST_DAY)).sum()
    )


def test_a_window_before_verified_history_is_refused(universe, monkeypatch):
    def _must_not_load(**kwargs):
        raise AssertionError("the frame was loaded before the window was checked")

    monkeypatch.setattr(backtest, "load_eval_frame", _must_not_load)

    with pytest.raises(ValueError) as early:
        backtest.run_backtest(start="2024-12-02", end="2025-06-30")
    assert EARLIEST_VERIFIED in str(early.value)

    with pytest.raises(ValueError) as unbounded:
        backtest.run_backtest(end="2025-06-30")
    assert EARLIEST_VERIFIED in str(unbounded.value)


def test_the_flag_runs_it_and_labels_every_line(
    universe, model, monkeypatch, tmp_path, caplog
):
    frame = pd.concat([_frame(t, start="2024-12-02", periods=160)
                       for t in ("X.JK", "Y.JK")]).sort_index()
    fake = _isolate_run(monkeypatch, tmp_path, frame)
    caplog.set_level(logging.INFO)

    results = backtest.run_backtest(start="2024-12-02", allow_survivorship_bias=True)

    assert sorted(results["ticker"]) == ["X.JK", "Y.JK"]
    assert results.attrs["survivorship_biased"] is True
    assert fake.params_by_run["summary"]["survivorship_biased"] == "True"
    assert backtest.top_performers_header(results).startswith(PREFIX)

    messages = [record.getMessage() for record in caplog.records]
    first = next(i for i, m in enumerate(messages) if "BACKTEST SUMMARY" in m)
    summary = messages[first - 1:]
    assert len(summary) > 5
    unlabelled = [m for m in summary if not m.lstrip("\n").startswith(PREFIX)]
    assert unlabelled == [], f"summary lines without the {PREFIX} label: {unlabelled}"
    assert any("2025-01-02" in m and "2025-09-01" in m for m in summary), (
        "the summary does not state the membership file's covered range"
    )


def test_a_window_inside_coverage_is_not_labelled(
    universe, model, monkeypatch, tmp_path, caplog
):
    frame = _frame("Y.JK")
    _isolate_run(monkeypatch, tmp_path, frame)
    caplog.set_level(logging.INFO)

    results = backtest.run_backtest(start="2025-05-01")

    assert results.attrs["survivorship_biased"] is False
    assert not any(PREFIX in record.getMessage() for record in caplog.records)
    assert not backtest.top_performers_header(results).startswith(PREFIX)


def _stubbed_result(ticker, total_return, member_days):
    return {
        "metrics": {
            "ticker": ticker,
            "initial_capital": 1_000_000,
            "final_capital": 1_000_000 * (1 + total_return),
            "total_return": total_return,
            "total_return_pct": total_return * 100,
            "sharpe_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "win_rate": 0.0,
            "n_trades": 1,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "confidence_threshold": 0.5,
            "trade_size": 0.25,
            "slippage_bps": 0,
            "total_costs": 0.0,
            "buy_hold_return_pct": 0.0,
            "beats_buy_hold": False,
            "member_days": member_days,
        },
        "trades": [],
        "equity_curve": None,
        "plot_path": None,
    }


def test_headline_is_weighted_by_member_days(universe, monkeypatch, tmp_path, caplog):
    """200 member days at +10% and 50 at -10%: weighted 6.0%, unweighted 0.0%."""
    fake = _isolate_run(monkeypatch, tmp_path, _frame("Y.JK"))
    stubbed = {
        "X.JK": _stubbed_result("X.JK", 0.10, 200),
        "Y.JK": _stubbed_result("Y.JK", -0.10, 50),
    }
    monkeypatch.setattr(
        backtest, "backtest_ticker", lambda ticker, *a, **k: stubbed[ticker]
    )
    caplog.set_level(logging.INFO)

    results = backtest.run_backtest(tickers=["X.JK", "Y.JK"], start="2025-05-01")

    assert results.attrs["weighted_avg_return"] == pytest.approx(0.06)
    assert results.attrs["unweighted_avg_return"] == pytest.approx(0.0)
    assert fake.metrics["weighted_avg_return"] == pytest.approx(0.06)
    # The old key keeps its meaning, so docs/measurement-2026-10-13.md stays comparable.
    assert fake.metrics["avg_return"] == pytest.approx(0.0)

    text = "\n".join(record.getMessage() for record in caplog.records)
    assert "member-day-weighted" in text and "6.00%" in text
    assert "unweighted" in text and "0.00%" in text
    assert "Avg Return: 0.00%" in text, "the existing summary line is kept"
    assert "buy-and-hold over the same member days" in text
