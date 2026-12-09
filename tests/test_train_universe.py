"""Training on the right tickers and rows (dynamic LQ45 universe, Task 6).

Synthetic feature frames and a synthetic universe in ``tmp_path``; nothing here
trains a model.  ``train.main`` is driven in-process with the expensive collaborators
(``configure_fleet``, the shared-schema selection, the trainers and the index
writer) replaced by recorders, so each test asserts on the tickers and arguments
the real orchestration hands them.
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
    import train

# X leaves after 2025-06-30, Z joins on 2025-07-01, Y is a member throughout, W is
# listed but has never been a member.
SECURITIES = [
    ("X.JK", "Xray", "banking"),
    ("Y.JK", "Yankee", "banking"),
    ("Z.JK", "Zulu", "consumer"),
    ("W.JK", "Whiskey", "telco"),
]
SPELLS = [
    ("X.JK", "2025-01-02", "2025-06-30", "IDX-1"),
    ("Y.JK", "2025-01-02", "", "IDX-1"),
    ("Z.JK", "2025-07-01", "", "IDX-2"),
]
REVIEWS = [
    ("2025-01-02", "2024-12-20", "IDX-1", ""),
    ("2025-07-01", "2025-06-20", "IDX-2", "-X +Z"),
]


@pytest.fixture
def universe(tmp_path):
    return make_universe(
        tmp_path, securities=SECURITIES, spells=SPELLS, reviews=REVIEWS, index_size=2
    )


@pytest.fixture
def train_module(monkeypatch):
    """The ``train`` module with its schema cache and path global isolated."""
    # shap registers matplotlib colormaps on first import, which raises an
    # upstream PendingDeprecationWarning; pre-import it under a filter scoped to
    # that one category so every other warning still escalates.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PendingDeprecationWarning)
        import shap  # noqa: F401

    monkeypatch.setattr(train, "_GLOBAL_SCHEMA_CACHE", {}, raising=False)
    # ``main`` assigns this global; the monkeypatch restores it afterwards.
    monkeypatch.setattr(train, "FEATURES_PATH", train.FEATURES_PATH)
    return train


# ── The shared schema pool ───────────────────────────────────────────────────

def _pool_with_leak(universe_dates) -> pd.DataFrame:
    """A pooled panel where only *non-member* rows carry a perfect predictor.

    ``feat_leak`` equals the target on the days a ticker was not an index member
    and is noise on the days it was, so it is selected exactly when those
    non-member rows are pooled.
    """
    rng = np.random.default_rng(20261123)
    days = pd.bdate_range("2025-01-02", periods=250)
    members = {
        "X.JK": days <= pd.Timestamp("2025-06-30"),
        "Y.JK": np.ones(len(days), dtype=bool),
        "Z.JK": days >= pd.Timestamp("2025-07-01"),
    }
    frames = []
    for ticker, is_member in members.items():
        target = (rng.random(len(days)) > 0.5).astype(int)
        data = {f"feat_{i:03d}": rng.normal(size=len(days)) for i in range(5)}
        data["feat_leak"] = np.where(is_member, rng.normal(size=len(days)), target)
        data["target"] = target
        data["ticker"] = ticker
        frames.append(pd.DataFrame(data, index=days))
    return pd.concat(frames)


def test_schema_pool_is_member_rows_of_the_trained_tickers(
    train_module, universe, monkeypatch
):
    train = train_module
    pool = _pool_with_leak(universe)
    monkeypatch.setattr(train, "load_features", lambda path: pool)
    monkeypatch.setattr(train, "get_universe", lambda: universe)

    pooled_seen = []
    real_select = train._select_features_shap

    def recording_select(X, y, top_k=60):
        pooled_seen.append(X.copy())
        return real_select(X, y, top_k=top_k)

    monkeypatch.setattr(train, "_select_features_shap", recording_select)

    # Control: with no ticker list the old behaviour stands, non-member rows
    # included, and the leak is what SHAP picks.
    everything = train.select_global_feature_schema("p.parquet", top_k=1)
    assert everything == ["feat_leak"]
    assert len(pooled_seen[-1]) == len(pool)

    members_only = train.select_global_feature_schema(
        "p.parquet", top_k=1, tickers=["X.JK", "Y.JK", "Z.JK"]
    )
    assert "feat_leak" not in members_only
    member_rows = pooled_seen[-1]
    # X: 125 days to 2025-06-30, Z: 125 from 2025-07-01, Y: all 250.
    x_days = int((pool.index <= "2025-06-30").sum() / 3)
    assert len(member_rows) == x_days + (250 - x_days) + 250


def test_schema_pool_is_restricted_to_the_trained_tickers_and_the_cutoff(
    train_module, universe, monkeypatch
):
    train = train_module
    pool = _pool_with_leak(universe)
    monkeypatch.setattr(train, "load_features", lambda path: pool)
    monkeypatch.setattr(train, "get_universe", lambda: universe)

    sizes = []
    monkeypatch.setattr(
        train, "_select_features_shap",
        lambda X, y, top_k=60: sizes.append(len(X)) or X.iloc[:, :1],
    )

    train.select_global_feature_schema("p.parquet", tickers=["Y.JK"])
    assert sizes[-1] == 250

    # The cutoff and the member filter compose: Y to 2025-03-31 only.
    cutoff = pd.Timestamp("2025-03-31")
    train.select_global_feature_schema("p.parquet", tickers=["Y.JK"], as_of=cutoff)
    assert sizes[-1] == int((pool[pool["ticker"] == "Y.JK"].index <= cutoff).sum())


def test_tickers_are_part_of_the_schema_cache_key(train_module, universe, monkeypatch):
    train = train_module
    pool = _pool_with_leak(universe)
    monkeypatch.setattr(train, "load_features", lambda path: pool)
    monkeypatch.setattr(train, "get_universe", lambda: universe)

    calls = []
    monkeypatch.setattr(
        train, "_select_features_shap",
        lambda X, y, top_k=60: calls.append(1) or X.iloc[:, :1],
    )
    train.select_global_feature_schema("p.parquet", tickers=["Y.JK"])
    train.select_global_feature_schema("p.parquet", tickers=["Y.JK"])
    assert len(calls) == 1
    train.select_global_feature_schema("p.parquet", tickers=["Y.JK", "Z.JK"])
    assert len(calls) == 2


# ── Ticker selection in the CLI ──────────────────────────────────────────────

@pytest.fixture
def cli(train_module, universe, monkeypatch):
    """``train.main`` with every expensive collaborator recorded, not run."""
    train = train_module
    seen = {"schema": [], "sequential": [], "index": [], "tasks": []}

    monkeypatch.setattr(train, "get_universe", lambda: universe)
    monkeypatch.setattr(train, "wib_today", lambda: date(2025, 6, 16))
    monkeypatch.setattr(train, "configure_fleet", lambda *a, **k: None)
    monkeypatch.setattr(train, "write_model_index", lambda entries: seen["index"].append(entries))
    monkeypatch.setattr(train, "missing_model_folders", lambda entries, root=None: [])

    def fake_schema(path=None, **kwargs):
        seen["schema"].append((path, kwargs))
        return ["feat_000", "feat_001"]

    def fake_sequential(tickers, **kwargs):
        seen["sequential"].append((list(tickers), kwargs))
        return {t: "folder" for t in tickers}

    monkeypatch.setattr(train, "select_global_feature_schema", fake_schema)
    monkeypatch.setattr(train, "_train_sequentially", fake_sequential)

    def run(*argv):
        return train.main(["--features", "features.csv", *argv])

    run.seen = seen
    run.train = train
    return run


def test_default_tickers_include_announced_entrants(cli):
    # 2025-06-16: Z has not joined yet (2025-07-01) but is announced.
    assert cli() == 0
    tickers, _ = cli.seen["sequential"][-1]
    assert tickers == ["X.JK", "Y.JK", "Z.JK"]
    assert "W.JK" not in tickers
    # The shared schema is selected over exactly those tickers.
    assert cli.seen["schema"][-1][1]["tickers"] == tickers
    assert cli.seen["index"][-1] == {t: "folder" for t in tickers}


def test_default_tickers_exclude_ex_members(cli, monkeypatch):
    monkeypatch.setattr(cli.train, "wib_today", lambda: date(2025, 8, 1))
    cli()
    tickers, _ = cli.seen["sequential"][-1]
    assert tickers == ["Y.JK", "Z.JK"]


def test_eval_end_trains_everyone_who_was_a_member_in_the_window(cli):
    # Holdout 2025-06-12 .. 2025-07-15: X was a member until 06-30 and Z joined
    # on 07-01; both belong to the fleet.  W never was.
    cli("--as-of", "2025-06-12", "--eval-end", "2025-07-15")
    tickers, kwargs = cli.seen["sequential"][-1]
    assert tickers == ["X.JK", "Y.JK", "Z.JK"]
    assert kwargs["as_of"] == "2025-06-12"

    # A window that closes before Z joins does not include it.
    cli("--as-of", "2025-06-12", "--eval-end", "2025-06-20")
    assert cli.seen["sequential"][-1][0] == ["X.JK", "Y.JK"]

    # A window that opens after X left does not include it (the window starts the
    # day after the cutoff).
    cli("--as-of", "2025-06-30", "--eval-end", "2025-07-15")
    assert cli.seen["sequential"][-1][0] == ["Y.JK", "Z.JK"]


def test_as_of_without_eval_end_keeps_the_default_selection(cli, caplog):
    with caplog.at_level(logging.INFO, logger="train"):
        cli("--as-of", "2025-06-12")
    assert cli.seen["sequential"][-1][0] == ["X.JK", "Y.JK", "Z.JK"]
    assert "--eval-end" in caplog.text


def test_all_listed_trains_every_ticker_ever_listed(cli):
    cli("--all-listed")
    assert cli.seen["sequential"][-1][0] == ["X.JK", "Y.JK", "Z.JK", "W.JK"]


def test_ticker_flag_accepts_a_listed_never_member(cli):
    cli("--ticker", "W.JK")
    assert cli.seen["sequential"][-1][0] == ["W.JK"]


def test_tune_slices_the_selected_list(cli, monkeypatch):
    monkeypatch.setitem(cli.train.TRAINING_CONFIG, "tune_top_n_tickers", 2)
    cli("--tune")
    assert cli.seen["sequential"][-1][0] == ["X.JK", "Y.JK"]


@pytest.mark.parametrize("argv", [
    ["--eval-end", "2025-07-15"],
    ["--as-of", "2025-07-15", "--eval-end", "2025-07-15"],
    ["--as-of", "2025-07-15", "--eval-end", "2025-07-01"],
    ["--as-of", "2025-06-12", "--eval-end", "not-a-date"],
    ["--ticker", "NOPE.JK"],
    ["--ticker", "X.JK", "--eval-end", "2025-07-15"],
    ["--ticker", "X.JK", "--as-of", "2025-07-15", "--eval-end", "2025-07-01"],
])
def test_bad_selection_is_refused_with_exit_code_2(cli, argv):
    with pytest.raises(SystemExit) as exc:
        cli(*argv)
    assert exc.value.code == 2
    assert not cli.seen["sequential"]
    assert not cli.seen["index"]


def test_eval_end_without_as_of_is_refused(cli, capsys):
    with pytest.raises(SystemExit) as exc:
        cli("--eval-end", "2025-07-15")
    assert exc.value.code == 2
    assert "--as-of" in capsys.readouterr().err


def test_unknown_ticker_is_refused(cli, capsys):
    with pytest.raises(SystemExit) as exc:
        cli("--ticker", "NOPE.JK")
    assert exc.value.code == 2
    assert "NOPE.JK" in capsys.readouterr().err


# ── The parallel path ────────────────────────────────────────────────────────

def test_parallel_path_forwards_the_selected_tickers_and_arguments(cli, monkeypatch):
    import joblib

    tasks = []
    monkeypatch.setattr(
        cli.train, "_train_one", lambda task: tasks.append(task) or (task[0], True, "f")
    )

    class SerialParallel:
        def __init__(self, *a, **k):
            pass

        def __call__(self, calls):
            return [fn(*args, **kwargs) for fn, args, kwargs in calls]

    monkeypatch.setattr(joblib, "Parallel", SerialParallel)

    cli("--parallel", "--as-of", "2025-06-12", "--eval-end", "2025-07-15")
    assert tasks == [
        (t, False, "features.csv", ["feat_000", "feat_001"], "2025-06-12")
        for t in ["X.JK", "Y.JK", "Z.JK"]
    ]
    assert not cli.seen["sequential"]
    assert cli.seen["index"][-1] == {t: "f" for t in ["X.JK", "Y.JK", "Z.JK"]}


# ── Short history ────────────────────────────────────────────────────────────

def _short_frame(ticker: str, n_rows: int) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2025-01-02", periods=n_rows)
    data = {f"feat_{i:03d}": rng.normal(size=n_rows) for i in range(3)}
    data["target"] = (rng.random(n_rows) > 0.5).astype(int)
    data["ticker"] = ticker
    return pd.DataFrame(data, index=days)


def test_short_history_ticker_is_skipped_with_a_warning(train_module, monkeypatch, caplog):
    train = train_module
    frame = _short_frame("NEW.JK", 12)
    monkeypatch.setattr(train, "load_features", lambda path: frame)

    with caplog.at_level(logging.WARNING, logger="train"):
        folder = train.train("NEW.JK", feature_columns=["feat_000"])
    assert folder is None
    skipped = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(skipped) == 1
    assert "NEW.JK" in skipped[0].getMessage()
    assert "12 rows" in skipped[0].getMessage()


def test_ticker_listed_after_the_cutoff_is_skipped_not_failed(
    train_module, monkeypatch, caplog
):
    """A new entrant of the evaluation window has no rows at or before as_of."""
    train = train_module
    frame = _short_frame("LATE.JK", 150)
    monkeypatch.setattr(train, "load_features", lambda path: frame)

    with caplog.at_level(logging.WARNING, logger="train"):
        folder = train.train(
            "LATE.JK", feature_columns=["feat_000"], as_of="2024-12-31"
        )
    assert folder is None
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("LATE.JK" in m and "0 rows" in m for m in messages), messages


def test_one_short_ticker_does_not_stop_the_others(train_module, monkeypatch, caplog):
    train = train_module
    frame = pd.concat([_short_frame("NEW.JK", 12), _short_frame("OLD.JK", 12)])
    monkeypatch.setattr(train, "load_features", lambda path: frame)
    monkeypatch.setattr(train, "IS_CI", True)

    with caplog.at_level(logging.WARNING, logger="train"):
        entries = train._train_sequentially(
            ["NEW.JK", "OLD.JK"], tune=False, feature_columns=["feat_000"],
            use_shap=False, expand_cv=False, blend_lgbm=False,
        )
    assert entries == {}
    text = caplog.text
    assert "NEW.JK" in text and "OLD.JK" in text


def test_parallel_worker_skips_a_short_ticker_with_the_same_warning(
    train_module, monkeypatch, caplog
):
    train = train_module
    monkeypatch.setattr(train, "load_features", lambda path: _short_frame("NEW.JK", 12))
    with caplog.at_level(logging.WARNING, logger="train"):
        result = train._train_one(("NEW.JK", False, "f.csv", ["feat_000"], None))
    assert result == ("NEW.JK", True, None)
    assert "NEW.JK" in caplog.text and "12 rows" in caplog.text



def test_the_done_line_counts_only_tickers_that_logged_a_model(cli, monkeypatch, caplog):
    """A skipped ticker (too few rows) returns ``ok`` with no folder; it was not trained."""
    import joblib

    outcomes = {"X.JK": ("X.JK", True, "f"), "Y.JK": ("Y.JK", True, None),
                "Z.JK": ("Z.JK", False, None)}
    monkeypatch.setattr(cli.train, "_train_one", lambda task: outcomes[task[0]])
    monkeypatch.setattr(cli.train, "IS_CI", False)

    class SerialParallel:
        def __init__(self, *a, **k):
            pass

        def __call__(self, calls):
            return [fn(*args, **kwargs) for fn, args, kwargs in calls]

    monkeypatch.setattr(joblib, "Parallel", SerialParallel)
    with caplog.at_level(logging.INFO, logger="train"):
        cli("--parallel")
    done = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Done:")]
    assert done == ["Done: 1/3 tickers trained; not trained (skipped or failed): Y.JK, Z.JK"]
