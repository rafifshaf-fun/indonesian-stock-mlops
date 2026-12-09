"""Dated LQ45 universe: who was in the index on a given day.

The single reader of three hand-maintained CSVs under ``data/universe/``:

* ``securities.csv``      ticker, name, sector -- every stock that was ever a member.
* ``lq45_membership.csv`` ticker, start, end, source -- one row per continuous spell.
* ``lq45_reviews.csv``    effective, announced, source, changes -- one row per review,
  including reviews that changed nothing (``changes`` is then empty).

Conventions
-----------
* Tickers carry the ``.JK`` suffix in every file except ``changes``, which uses bare
  IDX codes as ``+CODE`` / ``-CODE`` tokens (``-MAPI +ERAA``).
* A spell's ``start`` is its effective date and its ``end`` is the trading day before
  the next effective date (empty ``end`` = still a member), both on
  :mod:`market_calendar`'s calendar.
* The earliest review is the baseline: every member on that date starts on it, so it
  is exempt from the "every spell change is explained by a review" check.

This module must not import ``config`` (``config`` derives ``TICKERS`` from it, and
installs the root logging config on import).
"""
from __future__ import annotations

import bisect
import logging
import os
import re
import threading
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from market_calendar import is_trading_day, wib_today

LOGGER = logging.getLogger(__name__)

INDEX_SIZE: int = 45
DEFAULT_ROOT = Path("data/universe")
_REPO_ROOT = Path(__file__).resolve().parent.parent

SECTOR_NAMES = frozenset({
    "banking", "energy_mining", "telco", "consumer",
    "infra_construction", "conglomerate_auto", "tech_other",
})
_QUARTER_MONTHS = (2, 5, 8, 11)
_TOKEN = re.compile(r"^([+-])([A-Za-z0-9]+)$")

_SECURITIES = "securities.csv"
_MEMBERSHIP = "lq45_membership.csv"
_REVIEWS = "lq45_reviews.csv"


class UniverseError(ValueError):
    """The universe files are missing, malformed or inconsistent."""


@dataclass(frozen=True)
class Spell:
    ticker: str
    start: date
    end: date | None
    source: str


@dataclass(frozen=True)
class _Review:
    row: int
    effective: date
    changes: tuple[tuple[str, str], ...]   # (sign, ticker)


def _read(root: Path, name: str, columns: list[str]) -> pd.DataFrame:
    path = root / name
    if not path.is_file():
        raise UniverseError(f"{name}: file not found at {path}")
    try:
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str,
                         skipinitialspace=True, keep_default_na=False)
    except Exception as exc:
        raise UniverseError(f"{name}: cannot be parsed ({exc})") from exc
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise UniverseError(f"{name}: missing column(s) {missing}")
    return df[columns].apply(lambda col: col.str.strip())


def _parse_date(name: str, row: int, column: str, text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise UniverseError(f"{name} row {row}: {column} {text!r} is not an ISO date") from None


def _ticker(name: str, row: int, text: str) -> str:
    ticker = text.strip().upper()
    if not ticker.endswith(".JK") or len(ticker) <= 3:
        raise UniverseError(f"{name} row {row}: ticker {text!r} must carry the .JK suffix")
    return ticker


def _require_trading_day(name: str, row: int, column: str, day: date) -> None:
    if not is_trading_day(day):
        raise UniverseError(f"{name} row {row}: {column} {day} is not a trading day")


def _previous_trading_day(day: date) -> date:
    day -= timedelta(days=1)
    while not is_trading_day(day):
        day -= timedelta(days=1)
    return day


def _next_trading_day(day: date) -> date:
    day += timedelta(days=1)
    while not is_trading_day(day):
        day += timedelta(days=1)
    return day


def _on_or_before(day: date) -> date:
    while not is_trading_day(day):
        day -= timedelta(days=1)
    return day


class Universe:
    """Point-in-time LQ45 membership. Build with :meth:`load`."""

    def __init__(self, securities: dict[str, tuple[str, str]], spells: list[Spell],
                 reviews: list[_Review], index_size: int):
        self._securities = securities
        self._spells = sorted(spells, key=lambda s: (s.start, s.ticker))
        self._by_ticker: dict[str, list[Spell]] = {}
        for spell in self._spells:
            self._by_ticker.setdefault(spell.ticker, []).append(spell)
        self._reviews = sorted(reviews, key=lambda r: r.effective)
        self._index_size = index_size
        self._cache: dict[date, list[str]] = {}

    # ── loading and validation ──────────────────────────────────────────────

    @classmethod
    def load(cls, root: Path = DEFAULT_ROOT, *, index_size: int = INDEX_SIZE) -> "Universe":
        root = Path(root)
        if not root.is_absolute():
            root = _REPO_ROOT / root

        sec_df = _read(root, _SECURITIES, ["ticker", "name", "sector"])
        securities: dict[str, tuple[str, str]] = {}
        for i, (ticker, name, sector) in enumerate(sec_df.itertuples(index=False), start=2):
            ticker = _ticker(_SECURITIES, i, ticker)
            if ticker in securities:
                raise UniverseError(f"{_SECURITIES} row {i}: duplicate ticker {ticker}")
            if sector not in SECTOR_NAMES:
                raise UniverseError(
                    f"{_SECURITIES} row {i}: unknown sector {sector!r} for {ticker} "
                    f"(expected one of {sorted(SECTOR_NAMES)})")
            securities[ticker] = (name, sector)

        spells = cls._read_spells(root, securities)
        reviews = cls._read_reviews(root)
        universe = cls(securities, spells, reviews, index_size)
        universe._validate()
        return universe

    @staticmethod
    def _read_spells(root: Path, securities: dict) -> list[Spell]:
        df = _read(root, _MEMBERSHIP, ["ticker", "start", "end", "source"])
        spells = []
        for i, (ticker, start_s, end_s, source) in enumerate(df.itertuples(index=False), start=2):
            ticker = _ticker(_MEMBERSHIP, i, ticker)
            if ticker not in securities:
                raise UniverseError(
                    f"{_MEMBERSHIP} row {i}: ticker {ticker!r} is not in {_SECURITIES}")
            if not source:
                raise UniverseError(f"{_MEMBERSHIP} row {i}: source is required for {ticker}")
            start = _parse_date(_MEMBERSHIP, i, "start", start_s)
            _require_trading_day(_MEMBERSHIP, i, "start", start)
            end = None
            if end_s:
                end = _parse_date(_MEMBERSHIP, i, "end", end_s)
                _require_trading_day(_MEMBERSHIP, i, "end", end)
                if end < start:
                    raise UniverseError(f"{_MEMBERSHIP} row {i}: end {end} is before start {start}")
            spells.append(Spell(ticker, start, end, source))
        return spells

    @staticmethod
    def _read_reviews(root: Path) -> list[_Review]:
        df = _read(root, _REVIEWS, ["effective", "announced", "source", "changes"])
        reviews, seen = [], set()
        for i, (eff_s, ann_s, source, changes_s) in enumerate(df.itertuples(index=False), start=2):
            effective = _parse_date(_REVIEWS, i, "effective", eff_s)
            _require_trading_day(_REVIEWS, i, "effective", effective)
            if ann_s:
                _parse_date(_REVIEWS, i, "announced", ann_s)
            if not source:
                raise UniverseError(f"{_REVIEWS} row {i}: source is required")
            if effective in seen:
                raise UniverseError(f"{_REVIEWS} row {i}: duplicate review for {effective}")
            seen.add(effective)
            tokens = []
            for token in changes_s.split():
                m = _TOKEN.match(token)
                if not m:
                    raise UniverseError(
                        f"{_REVIEWS} row {i}: change {token!r} is not +CODE or -CODE")
                tokens.append((m.group(1), m.group(2).upper() + ".JK"))
            reviews.append(_Review(i, effective, tuple(tokens)))
        if not reviews:
            raise UniverseError(f"{_REVIEWS}: no review rows; the baseline review is required")
        return reviews

    def _validate(self) -> None:
        self._check_overlaps()
        self._check_counts()
        self._check_reviews()

    def _check_overlaps(self) -> None:
        for ticker, spells in self._by_ticker.items():
            for prev, cur in zip(spells, spells[1:]):
                if prev.end is None or cur.start <= prev.end:
                    raise UniverseError(
                        f"{_MEMBERSHIP}: spells for {ticker} overlap "
                        f"({prev.start}..{prev.end or 'open'} and {cur.start}..{cur.end or 'open'})")

    def _check_counts(self) -> None:
        if not self._spells:
            raise UniverseError(f"{_MEMBERSHIP}: no membership rows")
        first = self._spells[0].start
        last = max([r.effective for r in self._reviews] + [s.start for s in self._spells])
        days, day = [], first
        while day <= last:
            if is_trading_day(day):
                days.append(day)
            day += timedelta(days=1)
        diff = [0] * (len(days) + 1)
        for spell in self._spells:
            lo = bisect.bisect_left(days, spell.start)
            hi = len(days) if spell.end is None else bisect.bisect_right(days, spell.end)
            diff[lo] += 1
            diff[hi] -= 1
        running = 0
        for idx, day in enumerate(days):
            running += diff[idx]
            if running != self._index_size:
                raise UniverseError(
                    f"{_MEMBERSHIP}: expected {self._index_size} members on {day}, "
                    f"found {running}")

    def _check_reviews(self) -> None:
        baseline = self._reviews[0].effective
        starts = {(s.ticker, s.start) for s in self._spells}
        ends = {(s.ticker, s.end) for s in self._spells if s.end is not None}
        explained_starts, explained_ends = set(), set()
        for review in self._reviews:
            before = _previous_trading_day(review.effective)
            for sign, ticker in review.changes:
                if sign == "+":
                    if (ticker, review.effective) not in starts:
                        raise UniverseError(
                            f"{_REVIEWS} row {review.row}: +{ticker} but {_MEMBERSHIP} has no "
                            f"spell for it starting {review.effective}")
                    explained_starts.add((ticker, review.effective))
                else:
                    if review.effective == baseline:
                        continue
                    if (ticker, before) not in ends:
                        raise UniverseError(
                            f"{_REVIEWS} row {review.row}: -{ticker} but {_MEMBERSHIP} has no "
                            f"spell for it ending {before}")
                    explained_ends.add((ticker, before))
        for ticker, start in sorted(starts - explained_starts):
            if start > baseline:
                raise UniverseError(
                    f"{_MEMBERSHIP}: {ticker} starts {start} but no review in {_REVIEWS} "
                    f"adds it on that date")
        for ticker, end in sorted(ends - explained_ends):
            # An end whose effective date is on or before the baseline predates the reviews.
            if _next_trading_day(end) > baseline:
                raise UniverseError(
                    f"{_MEMBERSHIP}: {ticker} ends {end} but no review in {_REVIEWS} "
                    f"removes it effective the next trading day")

    # ── queries ─────────────────────────────────────────────────────────────

    def members_on(self, d: date) -> list[str]:
        d = _on_or_before(d)
        cached = self._cache.get(d)
        if cached is None:
            cached = sorted(s.ticker for s in self._spells
                            if s.start <= d and (s.end is None or d <= s.end))
            self._cache[d] = cached
        return list(cached)

    def current_members(self) -> list[str]:
        return self.members_on(wib_today())

    def members_from(self, d: date) -> list[str]:
        later = {s.ticker for s in self._spells if s.start > d}
        return sorted(set(self.members_on(d)) | later)

    def members_during(self, start: date, end: date) -> list[str]:
        """Everyone who was a member on at least one trading day in ``start..end``.

        A non-trading ``start`` snaps *forward* to the next session (the window
        opens there); snapping it back would pull in the previous session's
        members, e.g. a stock whose last member day was the Friday before a
        Saturday start.  ``end`` is compared as given, which is the same as
        snapping it back.
        """
        if not is_trading_day(start):
            start = _next_trading_day(start)
        return sorted({s.ticker for s in self._spells
                       if s.start <= end and (s.end is None or s.end >= start)})

    def all_tickers(self) -> list[str]:
        return list(self._securities)

    def is_member(self, ticker: str, d: date) -> bool:
        return ticker in self.members_on(d)

    def membership(self, ticker: str) -> list[Spell]:
        return list(self._by_ticker.get(ticker, []))

    def sector_of(self, ticker: str) -> str:
        return self._security(ticker)[1]

    def name_of(self, ticker: str) -> str:
        return self._security(ticker)[0]

    def _security(self, ticker: str) -> tuple[str, str]:
        try:
            return self._securities[ticker]
        except KeyError:
            raise UniverseError(f"{ticker!r} is not in {_SECURITIES}") from None

    def sector_peers_on(self, ticker: str, d: date) -> list[str]:
        sector = self.sector_of(ticker)
        return [t for t in self.members_on(d) if self._securities[t][1] == sector]

    def earliest_verified(self) -> date:
        return self._reviews[0].effective

    def latest_effective(self) -> date:
        """The last review row's effective date, including a review that changed nothing."""
        return self._reviews[-1].effective

    def review_staleness(self, today: date) -> list[date]:
        """Quarterly effective dates (first trading day of Feb/May/Aug/Nov) that have
        passed with no review on or after them."""
        latest = self._reviews[-1].effective
        missed = []
        for year in range(latest.year, today.year + 1):
            for month in _QUARTER_MONTHS:
                day = date(year, month, 1)
                while not is_trading_day(day):
                    day += timedelta(days=1)
                if latest < day <= today:
                    missed.append(day)
        return missed


_CACHED: Universe | None = None
_CACHED_KEY: tuple | None = None    # file signature _CACHED was loaded from
_FAILED_KEY: tuple | None = None    # file signature whose reload failed (logged once)
_LOCK = threading.Lock()


def _resolved_root() -> Path:
    root = Path(DEFAULT_ROOT)
    return root if root.is_absolute() else _REPO_ROOT / root


def _signature(root: Path) -> tuple:
    """``(root, (mtime_ns, size) per file)``: one ``os.stat`` per file, cheap per call."""
    sig: list = [str(root)]
    for name in (_SECURITIES, _MEMBERSHIP, _REVIEWS):
        try:
            st = os.stat(root / name)
            sig.append((st.st_mtime_ns, st.st_size))
        except OSError:
            sig.append(None)
    return tuple(sig)


def get_universe() -> Universe:
    """The process's universe, reloaded whenever a file under ``data/universe/`` changes.

    Each call stats the three CSVs; a changed modification time or size triggers
    a reload, so a long-running process (the API) sees an edit made by
    ``scripts/update_universe.py`` without a restart.  If the edited files do not
    validate, the universe loaded before the edit keeps being served and the
    failure is logged at ``error`` once for that edit (not once per call).  The
    very first load has nothing to fall back on, so it raises ``UniverseError``.
    """
    global _CACHED, _CACHED_KEY, _FAILED_KEY
    root = _resolved_root()
    key = _signature(root)
    with _LOCK:
        if _CACHED is not None and key in (_CACHED_KEY, _FAILED_KEY):
            return _CACHED
        if _CACHED is None:
            _CACHED = Universe.load(root, index_size=INDEX_SIZE)
            _CACHED_KEY, _FAILED_KEY = key, None
            return _CACHED
        try:
            fresh = Universe.load(root, index_size=INDEX_SIZE)
        except UniverseError as exc:
            _FAILED_KEY = key
            LOGGER.error(
                "%s changed but no longer validates, so the previous universe "
                "(loaded before the change) is still being served: %s", root, exc,
            )
            return _CACHED
        _CACHED, _CACHED_KEY, _FAILED_KEY = fresh, key, None
        LOGGER.info("Reloaded the LQ45 universe after a change to %s", root)
        return _CACHED


def reset_universe_cache() -> None:
    global _CACHED, _CACHED_KEY, _FAILED_KEY
    with _LOCK:
        _CACHED, _CACHED_KEY, _FAILED_KEY = None, None, None
