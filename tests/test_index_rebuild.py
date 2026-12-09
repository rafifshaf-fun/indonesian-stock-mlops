"""The index rebuild's exit criterion, and the one reader outside ``model_store``.

``scripts/build_model_index.py`` scans the logged models on disk and writes the
index through ``model_store.write_model_index``.  Two consequences of that scan
are pinned here.

**The exit code is scoped to the universe, not to the store.**  Training never
prunes a logged-model folder, so a retrain takes the store from 45 folders to
90; the 45 folders in git keep run ids that a fresh tracking DB does not have,
and *always will*.  Judging the rebuild by "every folder resolved" therefore made
every post-retrain rebuild exit 1 on a healthy store — and ``start.bat``'s weekly
path treats a non-zero exit as a failed step, so the API container would never be
recreated after the retrain that populated the index.  Failure is now counted
against the universe's members from today (``members_from(wib_today())``): an
unmapped universe still exits 1 (today's state), while stale folders are reported
at ``warning`` and do not fail the command.  The index itself maps every ticker
ever listed that has a model, ex-members included — the universe decides what is
served, not the index.

**``scripts/link_models.py`` reads both entry shapes.**  F10 changed an entry
from ``{"model_folder": ..., "match_score": ..., "n_features": ...}`` to the bare
folder name, because the two extra fields existed only to serve the deleted
feature-overlap guess.  That script is the only reader outside ``model_store``
and it still indexed ``info['model_folder']``, which raises
``TypeError: string indices must be integers`` on the new shape.

Both scripts are loaded by path: ``scripts/`` is not on ``pythonpath`` and the
application never imports them.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import types
from datetime import date

import pytest

from .test_universe import make_universe

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "scripts"

# ``scripts/build_model_index.py`` imports mlflow, which imports opentelemetry,
# whose runtime-context loader still calls the removed ``importlib.metadata``
# dict interface on Python 3.11 — a ``DeprecationWarning`` from upstream, and
# ``filterwarnings = ["error"]`` turns it into a collection error.  Same narrow
# filter, same reason, as ``tests/test_index_written.py`` and
# ``tests/test_feature_schema.py``.
pytestmark = pytest.mark.filterwarnings(
    "ignore:SelectableGroups dict interface is deprecated:DeprecationWarning"
)


def _load_script(name: str):
    """Import ``scripts/<name>.py`` by path, without touching ``sys.path``."""
    spec = importlib.util.spec_from_file_location(
        f"_rescue_script_{name}", SCRIPTS_DIR / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ═══════════════════════════════════════════════════════════════════════════════
# The rebuild's exit code — counted against the universe
# ═══════════════════════════════════════════════════════════════════════════════

class _FakeRun:
    """The two fields ``ticker_from_run`` reads."""

    def __init__(self, ticker: str):
        self.data = types.SimpleNamespace(
            tags={"mlflow.runName": f"xgb_{ticker}"}, params={}
        )


class _FakeClient:
    """A tracking client that knows only the run ids it was given."""

    def __init__(self, known: dict[str, str]):
        self._known = known
        self.asked: list[str] = []

    def get_run(self, run_id: str):
        self.asked.append(run_id)
        if run_id in self._known:
            return _FakeRun(self._known[run_id])
        raise RuntimeError(f"Run with id={run_id} not found")


def _logged_model(root: pathlib.Path, folder: str, run_id: str,
                  created: str | None = None) -> None:
    """A logged-model folder exactly as MLflow lays one out."""
    artifacts = root / folder / "artifacts"
    artifacts.mkdir(parents=True)
    text = f"run_id: {run_id}\n"
    if created is not None:
        text += f"utc_time_created: '{created}'\n"
    (artifacts / "MLmodel").write_text(text, encoding="utf-8")


# The synthetic universe: A leaves after 2026-01-09, D joins on 2026-01-12, B and C
# are members throughout and E is listed but has never been a member.  Pinned to
# 2026-01-12, ``members_from`` is B, C, D and ``all_tickers`` is A..E.
TODAY = date(2026, 1, 12)


@pytest.fixture
def universe(tmp_path_factory):
    return make_universe(tmp_path_factory.mktemp("universe"))


@pytest.fixture
def rebuild(tmp_path, monkeypatch, universe):
    """``build_model_index`` with its store and its tracking client redirected.

    ``model_store.model_dir`` is redirected too, so the writer it calls lands in
    ``tmp_path`` (``index_path()`` is derived from it) and the tracked
    ``mlruns/1/models/model_index.json`` cannot be touched by these tests.
    """
    import model_store

    module = _load_script("build_model_index")
    monkeypatch.setattr(model_store, "model_dir", lambda: tmp_path)
    monkeypatch.setattr(module, "get_universe", lambda: universe)
    monkeypatch.setattr(module, "wib_today", lambda: TODAY)
    # The script assigns the environment directly; pin the variable so teardown
    # restores whatever the suite had before.
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///<redirected>")
    return module


def _install_client(monkeypatch, module, known: dict[str, str]) -> _FakeClient:
    client = _FakeClient(known)
    monkeypatch.setattr(module, "mlflow", types.SimpleNamespace(
        set_tracking_uri=lambda uri: None,
        tracking=types.SimpleNamespace(MlflowClient=lambda: client),
    ))
    return client


def test_an_unmapped_universe_still_exits_one(rebuild, monkeypatch, tmp_path, caplog):
    """Today's artefacts: 45 folders, none resolvable, exit 1.

    The count that matters is ``0 of 45 tickers`` — expressed against the
    universe, which is what the command is judged on — not ``45 of 45 folders``.
    """
    for i in range(5):
        _logged_model(tmp_path, f"m-{i:04d}", f"run-{i}")
    _install_client(monkeypatch, rebuild, {})

    with caplog.at_level("WARNING"):
        status = rebuild.build_index()

    assert status == 1, "an index that maps no ticker is a failed rebuild"
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert sum("left unresolved" in message for message in warnings) == 5, warnings
    assert not (tmp_path / "model_index.json").exists(), \
        "a rebuild resolving nothing must not write an index"


def test_a_fully_mapped_universe_exits_zero_and_only_warns_about_stale_folders(
        rebuild, monkeypatch, tmp_path, caplog, universe):
    """After a retrain: every ticker resolves, the stale folders are just noise.

    This is the state the fix exists for.  A retrain adds 45 folders to a store
    that already has 45 committed ones whose runs are absent from the tracking
    DB; those stale folders are reported per folder at ``warning``, and the
    command still exits 0, so ``start.bat`` reaches its container restart.
    """
    tickers = universe.all_tickers()
    known: dict[str, str] = {}
    for i, ticker in enumerate(tickers):
        _logged_model(tmp_path, f"m-{i:04d}", f"run-{i}")
        known[f"run-{i}"] = ticker

    # Folders left behind by the previous store: their runs are not in the DB.
    for j in range(3):
        _logged_model(tmp_path, f"m-stale{j}", f"gone-{j}")
    # And one whose run resolves to a ticker outside the universe: the rebuild
    # must not map it, which is unresolved but not a stale folder.
    _logged_model(tmp_path, "m-outside", "run-outside")
    known["run-outside"] = "NOTA.JK"

    _install_client(monkeypatch, rebuild, known)

    with caplog.at_level("WARNING"):
        status = rebuild.build_index()

    assert status == 0, "a fully mapped universe is a healthy store, not a failure"

    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert sum("left unresolved" in message for message in warnings) == 4, warnings
    assert any("NOTA.JK" in message for message in warnings), warnings

    payload = json.loads((tmp_path / "model_index.json").read_text(encoding="utf-8"))
    assert payload["mapped_tickers"] == len(tickers)
    assert set(payload["ticker_to_model"]) == set(tickers)
    assert payload["total_models"] == len(tickers) + 4
    assert payload["indexed_models"] == len(tickers)


def test_the_universe_count_is_printed_and_the_stale_folders_are_summarised(
        rebuild, monkeypatch, tmp_path, capsys, universe):
    """The output has to say which number failed, or the exit code is a mystery.

    ``0/3`` and ``3 of 3`` are the current members; the folder count is context.
    """
    members = universe.members_from(TODAY)

    _logged_model(tmp_path, "m-a", "run-a")
    _install_client(monkeypatch, rebuild, {})

    assert rebuild.build_index() == 1

    out = capsys.readouterr().out
    assert f"0/{len(members)} ticker(s) in the universe" in out, out
    assert f"{len(members)} of {len(members)} ticker(s) in the universe" in out, out
    assert "1 logged model folder(s)" in out, out


def _map_tickers(tmp_path, monkeypatch, rebuild, tickers):
    """One logged model per ticker, each resolving to its ticker."""
    known = {}
    for i, ticker in enumerate(tickers):
        _logged_model(tmp_path, f"m-{i:04d}", f"run-{i}")
        known[f"run-{i}"] = ticker
    _install_client(monkeypatch, rebuild, known)


def _index(tmp_path) -> dict[str, str]:
    path = tmp_path / "model_index.json"
    return json.loads(path.read_text(encoding="utf-8"))["ticker_to_model"]


def test_an_ex_member_model_stays_in_the_index(rebuild, monkeypatch, tmp_path):
    """A left the index on 2026-01-09 but its model is still mapped, and the exit is 0."""
    _map_tickers(tmp_path, monkeypatch, rebuild, ["A.JK", "B.JK", "C.JK", "D.JK"])

    assert rebuild.build_index() == 0

    assert set(_index(tmp_path)) == {"A.JK", "B.JK", "C.JK", "D.JK"}


def test_a_retrained_ticker_maps_to_its_newest_model(rebuild, monkeypatch, tmp_path):
    """Training never prunes folders, so a retrained ticker has two; the newer wins.

    Folder names are random ids, so the older model can sort last.  The rebuild
    used to keep whichever folder the sorted scan met last, which on 2026-12-09
    left 31 of 81 tickers on the October models after a full retrain.  A folder
    whose MLmodel records no creation time counts as the oldest.
    """
    _logged_model(tmp_path, "m-aaaa", "run-new", "2026-12-09 14:58:51.153126")
    _logged_model(tmp_path, "m-zzzz", "run-old", "2026-10-14 03:12:07.000001")
    _logged_model(tmp_path, "m-yyyy", "run-undated")
    _logged_model(tmp_path, "m-cccc", "run-c", "2026-12-09 15:00:00.000000")
    _logged_model(tmp_path, "m-dddd", "run-d", "2026-12-09 15:00:01.000000")
    _install_client(monkeypatch, rebuild, {
        "run-new": "B.JK", "run-old": "B.JK", "run-undated": "B.JK",
        "run-c": "C.JK", "run-d": "D.JK",
    })

    assert rebuild.build_index() == 0

    assert _index(tmp_path)["B.JK"] == "m-aaaa"


def test_a_member_without_a_model_fails_the_rebuild(
        rebuild, monkeypatch, tmp_path, capsys):
    """D is a current member with no model: exit 1, and D is the one named."""
    _map_tickers(tmp_path, monkeypatch, rebuild, ["A.JK", "B.JK", "C.JK"])

    assert rebuild.build_index() == 1

    out = capsys.readouterr().out
    assert "1 of 3 ticker(s) in the universe have no model" in out, out
    assert "  D.JK" in out, out
    assert "A.JK" not in out.split("have no model", 1)[1], out


def test_an_ex_member_without_a_model_does_not(rebuild, monkeypatch, tmp_path, capsys):
    """A has no model but is not a current member: not counted, not reported, exit 0."""
    _map_tickers(tmp_path, monkeypatch, rebuild, ["B.JK", "C.JK", "D.JK"])

    assert rebuild.build_index() == 0

    assert set(_index(tmp_path)) == {"B.JK", "C.JK", "D.JK"}
    out = capsys.readouterr().out
    assert "A.JK" not in out, out


# ═══════════════════════════════════════════════════════════════════════════════
# scripts/link_models.py — tolerant of both entry shapes
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def linker(tmp_path, monkeypatch):
    """``link_models`` with its three directories redirected into ``tmp_path``.

    ``os`` is replaced by a shim whose ``symlink`` always succeeds, so the test
    pins the *reader* on both platforms: on Windows without symlink rights the
    real call takes the copy fallback, which has a pre-existing bug of its own
    (``dst_artifacts`` is never created before the per-file copy) and is not
    what this task changes.
    """
    import os

    module = _load_script("link_models")
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    index_file = models_dir / "model_index.json"
    by_ticker = tmp_path / "by_ticker"
    monkeypatch.setattr(module, "MODELS_DIR", str(models_dir))
    monkeypatch.setattr(module, "INDEX_FILE", str(index_file))
    monkeypatch.setattr(module, "BY_TICKER_DIR", str(by_ticker))
    monkeypatch.setattr(module, "os", types.SimpleNamespace(
        path=os.path, makedirs=os.makedirs, unlink=os.unlink,
        symlink=lambda *args, **kwargs: None,
    ))
    return module, models_dir, index_file


def test_the_link_script_reads_both_entry_shapes(linker, capsys):
    """A bare folder name and the legacy dict both resolve to a folder.

    F10 changed the entry to the bare string the writer produces.  This script
    is the only reader outside ``model_store`` (which normalises both), and it
    used to index the entry as a dict — raising ``TypeError`` the first time a
    retrain wrote the new shape.
    """
    module, models_dir, index_file = linker
    for folder in ("m-bare", "m-dict"):
        _logged_model(models_dir, folder, "run-1")
    index_file.write_text(json.dumps({"ticker_to_model": {
        "BBCA.JK": "m-bare",
        "BBRI.JK": {"model_folder": "m-dict", "match_score": 0.91, "n_features": 60},
    }}), encoding="utf-8")

    module.link_models()

    out = capsys.readouterr().out
    assert "m-bare" in out, out
    assert "m-dict" in out, out
    assert "Done: 2 tickers linked" in out, out


def test_an_entry_that_names_no_folder_is_skipped_not_a_crash(linker, capsys):
    """A malformed entry is reported and skipped; the other tickers still link."""
    module, models_dir, index_file = linker
    _logged_model(models_dir, "m-bare", "run-1")
    index_file.write_text(json.dumps({"ticker_to_model": {
        "BBCA.JK": "m-bare",
        "TLKM.JK": {"match_score": 0.91},
        "ASII.JK": None,
    }}), encoding="utf-8")

    module.link_models()

    out = capsys.readouterr().out
    assert "m-bare" in out, out
    assert "SKIP TLKM.JK" in out, out
    assert "SKIP ASII.JK" in out, out
    assert "Done: 1 tickers linked" in out, out
