#!/usr/bin/env python
"""Apply an announced LQ45 review to the dated universe files.

Run it when IDX *announces* a change (about a week before it takes effect), so
the retrain finishes before the change does and a new member never sits at "no
model".  Serving switches membership on the effective day by itself: a running
API re-reads ``data/universe/`` when the files change, so no restart is needed
for that.  A new entrant's *model* is served only after the follow-up retrain,
index rebuild and ``--force-recreate api``.

It closes each leaving spell on the trading day before ``--effective``, opens a
spell for each arrival on ``--effective``, adds unseen tickers to
``securities.csv`` and appends the review row to ``lq45_reviews.csv``.  The three
new files are built in a temporary directory beside the real ones and loaded
through ``Universe.load``; only if that validates are they renamed into place.
It fetches and trains nothing: it prints the follow-up commands.

Usage:
    python scripts/update_universe.py --effective 2027-02-01 --announced 2027-01-26 \\
        --source "<IDX announcement ref>" --remove XXXX --add YYYY:consumer
    python scripts/update_universe.py --effective 2027-02-01 --announced 2027-01-26 \\
        --source "<ref>" --no-change

Exit codes: 0 written, 2 bad arguments (nothing written), 3 validation failed
(nothing written), 4 a rename into place failed part-way (for example a file held
open by Excel on Windows): the files already replaced and those not replaced are
printed, the universe is left inconsistent, and ``git checkout -- data/universe/``
restores it before re-running.
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import sys
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from market_calendar import is_trading_day  # noqa: E402
from universe import (  # noqa: E402
    _REPO_ROOT, DEFAULT_ROOT, SECTOR_NAMES, Universe, UniverseError,
    reset_universe_cache,
)

_FILES = ("securities.csv", "lq45_membership.csv", "lq45_reviews.csv")

# A running API re-reads data/universe/ when the files change, and on Windows
# os.replace cannot rename over a file another process holds open — a reload
# landing between two replaces used to stop the update half-applied.  A read
# holds a file for about a millisecond, so a one-second budget waits it out
# while a file held for good (open in Excel) still fails with exit 4.
_REPLACE_ATTEMPTS = 20
_REPLACE_RETRY_DELAY = 0.05


def _replace_with_retry(src: Path, dst: Path) -> None:
    """``os.replace``, retried while the destination is briefly held open."""
    for attempt in range(1, _REPLACE_ATTEMPTS + 1):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == _REPLACE_ATTEMPTS:
                raise
            time.sleep(_REPLACE_RETRY_DELAY)

FOLLOW_UP = (
    "python src/ingest.py",
    "python scripts/ci_features.py",
    "python src/train.py --parallel --features data/processed/features.csv",
    "python scripts/build_model_index.py",
    "docker compose up -d --force-recreate api",
)


class _Refusal(Exception):
    """Bad arguments: exit 2 with nothing written."""


def _date(flag: str, text: str) -> date:
    try:
        return date.fromisoformat(text.strip())
    except ValueError:
        raise _Refusal(f"{flag} {text!r} is not an ISO date (YYYY-MM-DD)") from None


def _bare(text: str) -> str:
    code = text.strip().upper()
    return code[:-3] if code.endswith(".JK") else code


def _jk(code: str) -> str:
    return f"{_bare(code)}.JK"


def _before(day: date) -> date:
    day -= timedelta(days=1)
    while not is_trading_day(day):
        day -= timedelta(days=1)
    return day


def _after(day: date) -> date:
    day += timedelta(days=1)
    while not is_trading_day(day):
        day += timedelta(days=1)
    return day


def _line(cells) -> str:
    buf = io.StringIO()
    csv.writer(buf, lineterminator="").writerow(cells)
    return buf.getvalue()


def _fields(line: str) -> list[str]:
    return [c.strip() for c in next(csv.reader([line]))]


class _Table:
    """One CSV file as lines, so untouched rows are written back byte for byte."""

    def __init__(self, path: Path):
        raw = path.read_bytes()
        self.bom = raw.startswith(b"\xef\xbb\xbf")
        text = raw.decode("utf-8-sig")
        self.eol = "\r\n" if "\r\n" in text else "\n"
        self.lines = text.splitlines()

    def rows(self):
        for idx, line in enumerate(self.lines[1:], start=1):
            if line.strip():
                yield idx, _fields(line)

    def dump(self) -> bytes:
        text = self.eol.join(self.lines) + self.eol
        return text.encode("utf-8-sig" if self.bom else "utf-8")


def _parse_args(argv):
    p = argparse.ArgumentParser(
        prog="update_universe.py",
        description="Apply an announced LQ45 review to data/universe/.")
    p.add_argument("--effective", required=True, metavar="YYYY-MM-DD")
    p.add_argument("--announced", required=True, metavar="YYYY-MM-DD")
    p.add_argument("--source", required=True, help="IDX announcement reference")
    p.add_argument("--remove", action="append", default=[], metavar="TICKER")
    p.add_argument("--add", action="append", default=[], metavar="TICKER:SECTOR[:NAME]")
    p.add_argument("--no-change", action="store_true",
                   help="record a review that changed nothing")
    p.add_argument("--root", default=None, help="universe directory (tests)")
    return p.parse_args(argv)


def _apply(args, root: Path, notes: list[str]) -> dict[str, bytes]:
    effective = _date("--effective", args.effective)
    announced = _date("--announced", args.announced)
    source = args.source.strip()
    if not source:
        raise _Refusal("--source must not be empty")
    if not is_trading_day(effective):
        raise _Refusal(f"--effective {effective} is not a trading day; "
                       f"the next trading day is {_after(effective)}")
    if announced > effective:
        raise _Refusal(f"--announced {announced} is after --effective {effective}")
    if args.no_change and (args.add or args.remove):
        raise _Refusal("--no-change cannot be combined with --add or --remove")
    if not args.no_change and not (args.add or args.remove):
        raise _Refusal("give --add/--remove, or --no-change for a review that changed nothing")

    removes = [_jk(t) for t in args.remove]
    adds: list[tuple[str, str | None, str | None]] = []   # (ticker, sector, name)
    for spec in args.add:
        parts = spec.split(":", 2)
        sector = parts[1].strip().lower() if len(parts) > 1 and parts[1].strip() else None
        name = parts[2].strip() if len(parts) > 2 and parts[2].strip() else None
        adds.append((_jk(parts[0]), sector, name))
    add_tickers = [a[0] for a in adds]
    for ticker in removes + add_tickers:
        if not _bare(ticker[:-3]):
            raise _Refusal("an empty ticker was given")
    dupes = sorted({t for t in removes + add_tickers if (removes + add_tickers).count(t) > 1})
    if dupes:
        raise _Refusal(f"ticker(s) named more than once: {', '.join(dupes)}")

    tables = {name: _Table(root / name) for name in _FILES}
    sec, mem, rev = (tables[n] for n in _FILES)
    if effective in {_date("lq45_reviews.csv", r[0]) for _, r in rev.rows()}:
        raise _Refusal(f"lq45_reviews.csv already has a review effective {effective}")

    try:
        current = Universe.load(root)
    except UniverseError as exc:
        raise _Refusal(f"the existing universe files do not validate: {exc}") from None
    before = _before(effective)
    members = set(current.members_on(before))
    known = {r[0].upper(): r for _, r in sec.rows()}

    for ticker in removes:
        if ticker not in members:
            raise _Refusal(f"--remove {_bare(ticker[:-3])}: not a member on {before}")
    new_securities = []
    for ticker, sector, name in adds:
        if ticker in members:
            raise _Refusal(f"--add {ticker[:-3]}: already a member on {before}")
        if sector is not None and sector not in SECTOR_NAMES:
            raise _Refusal(f"--add {ticker[:-3]}: unknown sector {sector!r} "
                           f"(expected one of {sorted(SECTOR_NAMES)})")
        if ticker in known:
            if sector is not None and sector != known[ticker][2]:
                raise _Refusal(f"--add {ticker[:-3]}: securities.csv has sector "
                               f"{known[ticker][2]!r}, not {sector!r}")
        else:
            if sector is None:
                raise _Refusal(f"--add {ticker[:-3]}: a new ticker needs TICKER:SECTOR[:NAME]")
            if name is None:
                name = ticker[:-3]
                notes.append(f"{ticker} has no NAME, so its code was used as the name; "
                             f"fix its row in securities.csv")
            new_securities.append((ticker, name, sector))

    # Closing and opening spells, then the securities and review rows.
    for ticker in removes:
        for idx, row in mem.rows():
            if row[0].upper() != ticker:
                continue
            start = _date("lq45_membership.csv", row[1])
            end = _date("lq45_membership.csv", row[2]) if row[2] else None
            if start <= before and (end is None or before <= end):
                if end is not None:
                    raise _Refusal(f"--remove {ticker[:-3]}: its spell already ends {end}")
                mem.lines[idx] = _line([row[0], row[1], before.isoformat(), ",".join(row[3:])])
                break
    for ticker, _, _ in adds:
        mem.lines.append(_line([ticker, effective.isoformat(), "", source]))
    for row in new_securities:
        sec.lines.append(_line(row))
    changes = " ".join([f"-{_bare(t[:-3])}" for t in sorted(removes)]
                       + [f"+{_bare(t[:-3])}" for t in sorted(add_tickers)])
    rev.lines.append(_line([effective.isoformat(), announced.isoformat(), source, changes]))
    return {name: table.dump() for name, table in tables.items()}


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)

    root = Path(args.root) if args.root else DEFAULT_ROOT
    if not root.is_absolute():
        root = _REPO_ROOT / root
    notes: list[str] = []
    try:
        new_files = _apply(args, root, notes)
    except _Refusal as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: cannot read the universe files: {exc}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(dir=root, prefix=".update-universe-") as tmp:
        tmp_dir = Path(tmp)
        for name, data in new_files.items():
            (tmp_dir / name).write_bytes(data)
        try:
            Universe.load(tmp_dir)
        except UniverseError as exc:
            print(f"error: the change does not validate, nothing was written: {exc}",
                  file=sys.stderr)
            return 3
        replaced: list[str] = []
        try:
            for name in _FILES:
                _replace_with_retry(tmp_dir / name, root / name)
                replaced.append(name)
        except OSError as exc:
            missed = [name for name in _FILES if name not in replaced]
            print(f"error: could not replace {missed[0]} in {root}: {exc}", file=sys.stderr)
            print(f"replaced: {', '.join(replaced) or '(none)'}", file=sys.stderr)
            print(f"not replaced: {', '.join(missed)}", file=sys.stderr)
            if not replaced:
                print("No universe file was changed, so nothing was written. Close "
                      "whatever holds the file and run this command again.",
                      file=sys.stderr)
                return 4
            print("The universe files may now disagree with each other; if they do, "
                  "every entry point fails at import. Close whatever holds the file, "
                  "restore with", file=sys.stderr)
            print("  git checkout -- data/universe/", file=sys.stderr)
            print("and run this command again (that also discards any earlier "
                  "uncommitted change to data/universe/).", file=sys.stderr)
            return 4

    if root.resolve() == (_REPO_ROOT / DEFAULT_ROOT).resolve():
        reset_universe_cache()

    print(f"Universe updated: review effective {args.effective} written to {root}.")
    for note in notes:
        print(f"note: {note}")
    print("Next steps:")
    for command in FOLLOW_UP:
        print(f"  {command}")
    print("Serving switches membership on the effective day without a restart "
          "(a running API re-reads data/universe/ when it changes); a new entrant's "
          "model is served once the commands above have run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
