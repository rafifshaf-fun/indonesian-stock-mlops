"""scripts/update_universe.py: apply an LQ45 review, validate before writing."""
import importlib.util
from datetime import date
from pathlib import Path

import pytest

from universe import Universe

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "update_universe.py"
_spec = importlib.util.spec_from_file_location("update_universe", SCRIPT)
update_universe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(update_universe)

BASELINE = "2027-01-04"          # a Monday
EFFECTIVE = "2027-02-01"         # Monday; the trading day before is Friday 2027-01-29
TICKERS = [f"S{i:02d}" for i in range(45)]
FILES = ("securities.csv", "lq45_membership.csv", "lq45_reviews.csv")


def _write(path, text):
    path.write_bytes(text.encode("utf-8"))      # LF on every platform


@pytest.fixture
def root(tmp_path):
    sectors = ["banking", "consumer", "telco"]
    _write(tmp_path / "securities.csv",
        "ticker,name,sector\n" + "".join(
            f"{t}.JK,Stock {t},{sectors[i % 3]}\n" for i, t in enumerate(TICKERS))
        + "OLD1.JK,Old One,banking\n")
    _write(tmp_path / "lq45_membership.csv",
        "ticker,start,end,source\n" + "".join(
            f"{t}.JK,{BASELINE},,baseline\n" for t in TICKERS))
    _write(tmp_path / "lq45_reviews.csv",
        "effective,announced,source,changes\n"
        f"{BASELINE},2026-12-28,baseline,\n")
    return tmp_path


def snapshot(root):
    return {name: (root / name).read_bytes() for name in FILES}


def run(root, *args, effective=EFFECTIVE, announced="2027-01-26"):
    return update_universe.main(
        ["--root", str(root), "--effective", effective, "--announced", announced,
         "--source", "IDX test ref", *args])


def test_a_swap_closes_and_opens_spells_on_trading_days(root):
    assert run(root, "--remove", "S00", "--add", "NEWA:banking:New A") == 0
    uni = Universe.load(root)
    old = uni.membership("S00.JK")[0]
    assert old.end == date(2027, 1, 29)                      # Friday before Monday
    new = uni.membership("NEWA.JK")[0]
    assert (new.start, new.end, new.source) == (date(2027, 2, 1), None, "IDX test ref")
    assert uni.name_of("NEWA.JK") == "New A"
    assert uni.latest_effective() == date(2027, 2, 1)
    assert "NEWA.JK" in uni.members_on(date(2027, 2, 1))
    assert "S00.JK" not in uni.members_on(date(2027, 2, 1))
    reviews = (root / "lq45_reviews.csv").read_text().splitlines()
    assert reviews[-1] == "2027-02-01,2027-01-26,IDX test ref,-S00 +NEWA"


def test_the_diff_touches_only_changed_and_appended_rows(root):
    before = snapshot(root)
    assert run(root, "--remove", "S00", "--add", "NEWA:banking:New A") == 0
    for name in FILES:
        old = before[name].decode().splitlines()
        new = (root / name).read_text().splitlines()
        changed = [i for i, line in enumerate(old) if new[i] != line]
        assert len(new) >= len(old)
        assert all(new[i] == old[i] for i in range(len(old)) if i not in changed)
    assert len((root / "lq45_membership.csv").read_text().splitlines()) == 47


def test_no_change_writes_only_a_review_row(root):
    before = snapshot(root)
    assert run(root, "--no-change") == 0
    after = snapshot(root)
    assert after["securities.csv"] == before["securities.csv"]
    assert after["lq45_membership.csv"] == before["lq45_membership.csv"]
    assert after["lq45_reviews.csv"] == before["lq45_reviews.csv"] + \
        b"2027-02-01,2027-01-26,IDX test ref,\n"


def test_a_change_that_breaks_the_count_writes_nothing(root, capsys):
    before = snapshot(root)
    assert run(root, "--remove", "S00") == 3                 # 44 members: refused
    assert snapshot(root) == before
    assert "expected 45 members" in capsys.readouterr().err
    assert sorted(p.name for p in root.iterdir()) == sorted(FILES)   # no temp leftovers


def test_adding_an_unknown_sector_is_refused(root, capsys):
    before = snapshot(root)
    assert run(root, "--remove", "S00", "--add", "NEWA:crypto:New A") == 2
    assert snapshot(root) == before
    assert "crypto" in capsys.readouterr().err


def test_tickers_without_the_suffix_are_normalised(root, capsys):
    assert run(root, "--remove", "s00", "--add", "eraa:consumer") == 0
    uni = Universe.load(root)
    assert uni.membership("ERAA.JK")[0].start == date(2027, 2, 1)
    assert uni.name_of("ERAA.JK") == "ERAA"                  # no NAME: code used
    assert "fix" in capsys.readouterr().out
    assert "-S00 +ERAA" in (root / "lq45_reviews.csv").read_text()


def test_a_rejoining_ticker_keeps_its_row_and_gets_a_new_spell(root):
    assert run(root, "--remove", "S00", "--add", "OLD1:banking") == 0
    uni = Universe.load(root)
    assert uni.name_of("OLD1.JK") == "Old One"
    assert (root / "securities.csv").read_text().count("OLD1.JK") == 1
    assert len(uni.membership("OLD1.JK")) == 1


@pytest.mark.parametrize("args,effective,fragment", [
    (["--no-change"], "2027-02-06", "2027-02-08"),                       # Saturday
    (["--no-change"], BASELINE, "already has a review"),
    (["--remove", "NOPE", "--add", "NEWA:banking"], EFFECTIVE, "not a member"),
    (["--remove", "S00", "--add", "S01:banking"], EFFECTIVE, "already a member"),
    (["--remove", "S00", "--add", "OLD1:consumer"], EFFECTIVE, "sector"),
    (["--no-change", "--add", "NEWA:banking"], EFFECTIVE, "--no-change"),
    ([], EFFECTIVE, "--no-change"),
    (["--no-change"], "2027-13-01", "ISO date"),
])
def test_bad_arguments_exit_2_and_write_nothing(root, capsys, args, effective, fragment):
    before = snapshot(root)
    assert run(root, *args, effective=effective, announced="2026-12-28") == 2
    assert snapshot(root) == before
    assert fragment in capsys.readouterr().err


def test_announced_after_effective_is_refused(root, capsys):
    before = snapshot(root)
    code = update_universe.main(["--root", str(root), "--effective", EFFECTIVE,
                                "--announced", "2027-02-02", "--source", "x", "--no-change"])
    assert code == 2 and snapshot(root) == before
    assert "after --effective" in capsys.readouterr().err


def test_success_prints_the_follow_up_commands(root, capsys):
    assert run(root, "--no-change") == 0
    out = capsys.readouterr().out
    for command in ("src/ingest.py", "scripts/ci_features.py", "train.py --parallel",
                    "scripts/build_model_index.py", "docker compose up -d --force-recreate api"):
        assert command in out
    assert "without" in out or "no restart" in out


def test_crlf_and_bom_files_keep_their_format(root):
    for name in FILES:
        raw = (root / name).read_bytes().replace(b"\n", b"\r\n")
        (root / name).write_bytes(b"\xef\xbb\xbf" + raw)
    assert run(root, "--remove", "S00", "--add", "NEWA:banking:New A") == 0
    for name in FILES:
        raw = (root / name).read_bytes()
        assert raw.startswith(b"\xef\xbb\xbf")
        assert raw.count(b"\n") == raw.count(b"\r\n")


def test_a_file_held_open_briefly_is_retried_and_the_update_completes(
        root, monkeypatch):
    """A running API reloading the universe holds a CSV open for about a millisecond.

    On Windows ``os.replace`` refuses to rename over an open file, so a reload that
    lands between the three replaces made the update stop half-applied (exit 4) —
    10 of 25 runs with four concurrent readers.  A short lock must be waited out.
    """
    import os

    real_replace = os.replace
    refusals = {"lq45_reviews.csv": 3}

    def briefly_locked(src, dst):
        name = Path(dst).name
        if refusals.get(name, 0) > 0:
            refusals[name] -= 1
            raise PermissionError(13, "Access is denied", str(dst))
        return real_replace(src, dst)

    monkeypatch.setattr(update_universe.os, "replace", briefly_locked)
    monkeypatch.setattr(update_universe, "_REPLACE_RETRY_DELAY", 0)

    assert run(root, "--no-change") == 0
    assert refusals["lq45_reviews.csv"] == 0
    assert Universe.load(root, index_size=45)  # the three files agree again


def test_a_first_replace_that_fails_says_nothing_was_written(root, capsys, monkeypatch):
    """With no file replaced the universe is untouched; the message must not say otherwise."""
    def refused(src, dst):
        raise PermissionError(13, "Access is denied", str(dst))

    before = {name: (root / name).read_bytes() for name in FILES}
    monkeypatch.setattr(update_universe.os, "replace", refused)
    monkeypatch.setattr(update_universe, "_REPLACE_RETRY_DELAY", 0)

    assert run(root, "--no-change") == 4
    err = capsys.readouterr().err
    assert "nothing was written" in err
    assert "inconsistent" not in err
    assert {name: (root / name).read_bytes() for name in FILES} == before


@pytest.mark.parametrize("failing_call", [2, 3])
def test_a_replace_that_fails_midway_names_the_files_and_exits_4(
        root, capsys, monkeypatch, failing_call):
    """A file held open (Excel on Windows) makes ``os.replace`` raise part-way.

    The files already replaced and the ones that were not must be named, with
    the recovery command, because a half-applied review leaves universe files
    that fail validation and every entry point then dies at ``import config``.
    """
    import os

    real_replace = os.replace
    held = FILES[failing_call - 1]
    attempts = []

    def flaky(src, dst):
        attempts.append(Path(dst).name)
        if Path(dst).name == held:  # held open for good: every retry fails
            raise PermissionError(13, "The process cannot access the file", str(dst))
        return real_replace(src, dst)

    monkeypatch.setattr(update_universe.os, "replace", flaky)
    monkeypatch.setattr(update_universe, "_REPLACE_RETRY_DELAY", 0)
    assert run(root, "--no-change") == 4
    assert attempts.count(held) == update_universe._REPLACE_ATTEMPTS
    err = capsys.readouterr().err
    replaced, not_replaced = FILES[:failing_call - 1], FILES[failing_call - 1:]
    replaced_line = next(line for line in err.splitlines() if line.startswith("replaced:"))
    missed_line = next(line for line in err.splitlines() if line.startswith("not replaced:"))
    assert all(name in replaced_line for name in replaced)
    assert all(name in missed_line for name in not_replaced)
    assert not any(name in replaced_line for name in not_replaced)
    assert "git checkout -- data/universe/" in err
