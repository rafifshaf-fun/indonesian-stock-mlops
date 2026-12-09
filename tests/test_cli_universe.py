"""cli.py reads the universe: ``list``, ``status`` and the ``backtest`` forwarding.

Offline: the API is mocked as unreachable, the model index and the review
staleness are patched, and ``subprocess.run`` never launches anything.
"""
import subprocess
import sys
from datetime import date
from types import SimpleNamespace

import pytest

import cli
import model_store
from universe import get_universe


def _unreachable(monkeypatch):
    import requests

    def boom(*_a, **_k):
        raise requests.ConnectionError("connection refused")

    monkeypatch.setattr(requests, "get", boom)


def test_status_names_members_without_models_and_missed_reviews(monkeypatch, capsys):
    uni = get_universe()
    members = uni.current_members()
    unmapped = sorted([members[3], members[0]])
    index = {t: f"m-{t}" for t in members if t not in unmapped}
    monkeypatch.setattr(model_store, "load_model_index", lambda: index)
    missed = [date(2026, 11, 2), date(2027, 2, 1)]
    monkeypatch.setattr(uni, "review_staleness", lambda today: missed)
    _unreachable(monkeypatch)

    cli.cmd_status(SimpleNamespace())

    out = capsys.readouterr().out
    assert out.isascii()
    assert "API unreachable" in out
    assert f"Current members: {len(members)}" in out
    assert "[WARN]" in out
    assert f"without a model: {', '.join(unmapped)}" in out
    for d in missed:
        assert d.isoformat() in out


def test_status_reports_ok_when_models_and_reviews_are_complete(monkeypatch, capsys):
    uni = get_universe()
    index = {t: f"m-{t}" for t in uni.current_members()}
    monkeypatch.setattr(model_store, "load_model_index", lambda: index)
    monkeypatch.setattr(uni, "review_staleness", lambda today: [])
    _unreachable(monkeypatch)

    cli.cmd_status(SimpleNamespace())

    out = capsys.readouterr().out
    assert "[OK]" in out
    assert "[WARN]" not in out


def test_list_shows_sector_and_start(capsys):
    uni = get_universe()
    cli.cmd_list(SimpleNamespace())

    out = capsys.readouterr().out
    assert out.isascii()
    lines = out.splitlines()
    members = uni.current_members()
    for ticker in members:
        row = next(line for line in lines if line.startswith(ticker))
        assert uni.sector_of(ticker) in row
        assert uni.membership(ticker)[-1].start.isoformat() in row
    assert f"Total: {len(members)}" in out


def _capture_run(monkeypatch, returncode=0):
    calls = []

    def fake_run(cmd, *a, **k):
        calls.append(cmd)
        return SimpleNamespace(returncode=returncode)

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


def _backtest(argv, monkeypatch, returncode=0):
    calls = _capture_run(monkeypatch, returncode)
    args = cli.build_parser().parse_args(["backtest", *argv])
    rc = cli.cmd_backtest(args)
    return calls[0], rc


def _value(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def test_backtest_forwards_start_defaulting_to_earliest_verified(monkeypatch):
    cmd, rc = _backtest([], monkeypatch)
    assert _value(cmd, "--start") == get_universe().earliest_verified().isoformat()
    assert "--allow-survivorship-bias" not in cmd
    assert rc == 0


def test_backtest_forwards_every_option(monkeypatch):
    cmd, _ = _backtest(
        ["--start", "2025-01-02", "--end", "2025-06-30", "--slippage-bps", "25",
         "--ticker", "BBCA.JK", "--threshold", "0.6", "--allow-survivorship-bias"],
        monkeypatch)
    assert _value(cmd, "--start") == "2025-01-02"
    assert _value(cmd, "--end") == "2025-06-30"
    assert _value(cmd, "--slippage-bps") == "25"
    assert _value(cmd, "--ticker") == "BBCA.JK"
    assert _value(cmd, "--threshold") == "0.6"
    assert "--allow-survivorship-bias" in cmd


def test_backtest_propagates_the_exit_code(monkeypatch):
    _, rc = _backtest([], monkeypatch, returncode=2)
    assert rc == 2
