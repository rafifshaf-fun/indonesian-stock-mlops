"""Tests for the dated LQ45 universe module (synthetic CSVs, index_size=3)."""
from datetime import date

import pytest

import universe
from universe import Universe, UniverseError

SECURITIES = [
    ("A.JK", "Alpha", "banking"),
    ("B.JK", "Beta", "banking"),
    ("C.JK", "Gamma", "consumer"),
    ("D.JK", "Delta", "banking"),
    ("E.JK", "Epsilon", "telco"),
]
# A leaves after Friday 2026-01-09; D joins on Monday 2026-01-12.
SPELLS = [
    ("A.JK", "2026-01-05", "2026-01-09", "IDX-1"),
    ("B.JK", "2026-01-05", "", "IDX-1"),
    ("C.JK", "2026-01-05", "", "IDX-1"),
    ("D.JK", "2026-01-12", "", "IDX-2"),
]
REVIEWS = [
    ("2026-01-05", "2025-12-29", "IDX-1", ""),
    ("2026-01-12", "2026-01-05", "IDX-2", "-A +D"),
]


def make_universe(tmp_path, securities=SECURITIES, spells=SPELLS, reviews=REVIEWS,
                  index_size=3, bom=False, eol="\n", pad=False):
    def write(name, header, rows):
        lines = [",".join(header)]
        for row in rows:
            cells = [f'"{c}"' if " " in c else c for c in row]
            lines.append((" , " if pad else ",").join(cells))
        text = eol.join(lines) + eol
        (tmp_path / name).write_bytes(text.encode("utf-8-sig" if bom else "utf-8"))

    write("securities.csv", ["ticker", "name", "sector"], securities)
    write("lq45_membership.csv", ["ticker", "start", "end", "source"], spells)
    write("lq45_reviews.csv", ["effective", "announced", "source", "changes"], reviews)
    return Universe.load(tmp_path, index_size=index_size)


def d(s):
    return date.fromisoformat(s)


def test_members_on_respects_inclusive_bounds(tmp_path):
    u = make_universe(tmp_path)
    assert "A.JK" in u.members_on(d("2026-01-09"))
    after = u.members_on(d("2026-01-12"))
    assert "D.JK" in after and "A.JK" not in after
    assert after == sorted(after)


def test_members_on_before_any_spell_is_empty(tmp_path):
    assert make_universe(tmp_path).members_on(d("2025-12-31")) == []


def test_non_trading_day_answers_for_the_previous_session(tmp_path):
    u = make_universe(tmp_path)
    sunday = u.members_on(d("2026-01-11"))
    assert sunday == u.members_on(d("2026-01-09"))
    assert len(sunday) == 3


def test_current_members_uses_the_wib_date(tmp_path, monkeypatch):
    u = make_universe(tmp_path)
    monkeypatch.setattr(universe, "wib_today", lambda: d("2026-01-09"))
    assert u.current_members() == u.members_on(d("2026-01-09"))
    monkeypatch.setattr(universe, "wib_today", lambda: d("2026-01-13"))
    assert u.current_members() == u.members_on(d("2026-01-13"))


def test_members_from_includes_announced_entrants(tmp_path):
    u = make_universe(tmp_path)
    assert u.members_from(d("2026-01-09")) == ["A.JK", "B.JK", "C.JK", "D.JK"]
    assert u.members_from(d("2026-01-12")) == ["B.JK", "C.JK", "D.JK"]


def test_members_during_includes_mid_window_leavers(tmp_path):
    u = make_universe(tmp_path)
    assert u.members_during(d("2026-01-08"), d("2026-01-13")) == ["A.JK", "B.JK", "C.JK", "D.JK"]
    assert u.members_during(d("2026-01-12"), d("2026-01-13")) == ["B.JK", "C.JK", "D.JK"]


def test_a_rejoining_stock_has_two_spells_and_is_absent_in_the_gap(tmp_path):
    spells = [
        ("A.JK", "2026-01-05", "2026-01-09", "IDX-1"),
        ("A.JK", "2026-01-19", "", "IDX-3"),
        ("B.JK", "2026-01-05", "", "IDX-1"),
        ("C.JK", "2026-01-05", "", "IDX-1"),
        ("D.JK", "2026-01-12", "2026-01-15", "IDX-2"),
    ]
    reviews = REVIEWS + [("2026-01-19", "2026-01-12", "IDX-3", "-D +A")]
    u = make_universe(tmp_path, spells=spells, reviews=reviews)
    assert len(u.membership("A.JK")) == 2
    assert not u.is_member("A.JK", d("2026-01-14"))
    assert u.is_member("A.JK", d("2026-01-08"))
    assert u.is_member("A.JK", d("2026-01-19"))


def test_sector_peers_are_point_in_time(tmp_path):
    u = make_universe(tmp_path)
    assert u.sector_peers_on("A.JK", d("2026-01-09")) == ["A.JK", "B.JK"]
    assert u.sector_peers_on("B.JK", d("2026-01-12")) == ["B.JK", "D.JK"]
    assert u.sector_of("D.JK") == "banking"
    assert u.name_of("D.JK") == "Delta"
    assert u.all_tickers() == ["A.JK", "B.JK", "C.JK", "D.JK", "E.JK"]
    assert u.earliest_verified() == d("2026-01-05")


def test_overlapping_spells_for_one_ticker_are_rejected(tmp_path):
    spells = SPELLS + [("A.JK", "2026-01-08", "2026-01-09", "IDX-9")]
    with pytest.raises(UniverseError, match="lq45_membership.csv.*overlap"):
        make_universe(tmp_path, spells=spells)


def test_a_membership_ticker_missing_from_securities_is_rejected(tmp_path):
    with pytest.raises(UniverseError, match="lq45_membership.csv.*not in securities.csv"):
        make_universe(tmp_path, securities=SECURITIES[:3])


def test_an_unknown_sector_is_rejected(tmp_path):
    securities = [("A.JK", "Alpha", "crypto")] + SECURITIES[1:]
    with pytest.raises(UniverseError, match="securities.csv.*unknown sector"):
        make_universe(tmp_path, securities=securities)


def test_too_few_members_on_a_trading_day_is_rejected(tmp_path):
    spells = [s for s in SPELLS if s[0] != "C.JK"]
    with pytest.raises(UniverseError, match="expected 3 members.*found 2"):
        make_universe(tmp_path, spells=spells)


def test_too_many_members_on_a_trading_day_is_rejected(tmp_path):
    spells = SPELLS + [("E.JK", "2026-01-05", "", "IDX-1")]
    with pytest.raises(UniverseError, match="expected 3 members.*found 4"):
        make_universe(tmp_path, spells=spells)


def test_a_spell_with_no_source_is_rejected(tmp_path):
    spells = [SPELLS[0], SPELLS[1], SPELLS[2], ("D.JK", "2026-01-12", "", "")]
    with pytest.raises(UniverseError, match="lq45_membership.csv.*source"):
        make_universe(tmp_path, spells=spells)


def test_a_review_whose_changes_disagree_with_the_spells_is_rejected(tmp_path):
    reviews = [REVIEWS[0], ("2026-01-12", "2026-01-05", "IDX-2", "-A +E")]
    with pytest.raises(UniverseError, match="lq45_reviews.csv.*E.JK"):
        make_universe(tmp_path, reviews=reviews)


def test_a_spell_change_no_review_explains_is_rejected(tmp_path):
    reviews = [REVIEWS[0], ("2026-01-12", "2026-01-05", "IDX-2", "")]
    with pytest.raises(UniverseError, match="lq45_membership.csv.*no review"):
        make_universe(tmp_path, reviews=reviews)


def test_excel_saved_files_parse_identically(tmp_path):
    (tmp_path / "plain").mkdir()
    (tmp_path / "excel").mkdir()
    plain = make_universe(tmp_path / "plain")
    excel = make_universe(tmp_path / "excel", bom=True, eol="\r\n", pad=True)
    for day in ("2026-01-05", "2026-01-09", "2026-01-12", "2026-01-13"):
        assert excel.members_on(d(day)) == plain.members_on(d(day))
    assert excel.name_of("A.JK") == "Alpha"


def test_review_staleness_lists_missed_quarterly_dates(tmp_path):
    spells = [(t, "2026-01-05", "", "IDX-1") for t in ("A.JK", "B.JK", "C.JK")]
    reviews = [REVIEWS[0], ("2026-08-03", "2026-07-27", "IDX-5", "")]
    u = make_universe(tmp_path, spells=spells, reviews=reviews)
    assert u.review_staleness(d("2026-11-20")) == [d("2026-11-02")]
    assert u.review_staleness(d("2026-10-30")) == []
    reviews.append(("2026-11-02", "2026-10-26", "IDX-6", ""))
    u = make_universe(tmp_path, spells=spells, reviews=reviews)
    assert u.review_staleness(d("2026-11-20")) == []


def test_get_universe_caches_and_resets(monkeypatch, tmp_path):
    make_universe(tmp_path)
    monkeypatch.setattr(universe, "DEFAULT_ROOT", tmp_path)
    monkeypatch.setattr(universe, "INDEX_SIZE", 3)
    universe.reset_universe_cache()
    try:
        first = universe.get_universe()
        assert universe.get_universe() is first
        universe.reset_universe_cache()
        assert universe.get_universe() is not first
    finally:
        universe.reset_universe_cache()


def test_a_minus_token_with_no_spell_ending_before_the_effective_date_is_rejected(tmp_path):
    reviews = [REVIEWS[0], ("2026-01-12", "2026-01-05", "IDX-2", "-B +D")]
    with pytest.raises(UniverseError, match="lq45_reviews.csv.*-B.JK.*ending 2026-01-09"):
        make_universe(tmp_path, reviews=reviews)


def test_a_spell_end_no_review_explains_is_rejected_even_when_its_start_is(tmp_path):
    reviews = [REVIEWS[0], ("2026-01-12", "2026-01-05", "IDX-2", "+D")]
    with pytest.raises(UniverseError, match="lq45_membership.csv.*A.JK ends 2026-01-09"):
        make_universe(tmp_path, reviews=reviews)


def test_the_baseline_reviews_minus_token_needs_no_spell(tmp_path):
    reviews = [("2026-01-05", "2025-12-29", "IDX-1", "-E"), REVIEWS[1]]
    u = make_universe(tmp_path, reviews=reviews)
    assert u.earliest_verified() == d("2026-01-05")


def test_a_spell_ending_before_the_baseline_needs_no_review(tmp_path):
    spells = SPELLS + [
        ("B.JK", "2025-12-01", "2026-01-02", "IDX-0"),
        ("C.JK", "2025-12-01", "2026-01-02", "IDX-0"),
        ("E.JK", "2025-12-01", "2026-01-02", "IDX-0"),
    ]
    spells = [s for s in spells if s[0] not in ("B.JK", "C.JK") or s[1] != "2026-01-05"] + [
        ("B.JK", "2026-01-05", "", "IDX-1"), ("C.JK", "2026-01-05", "", "IDX-1")]
    u = make_universe(tmp_path, spells=spells)
    assert u.members_on(d("2026-01-02")) == ["B.JK", "C.JK", "E.JK"]
    assert u.members_on(d("2026-01-05")) == ["A.JK", "B.JK", "C.JK"]


def test_an_announced_entrant_is_absent_before_it_is_effective(tmp_path):
    u = make_universe(tmp_path)
    assert "D.JK" not in u.members_on(d("2026-01-09"))
    assert "D.JK" in u.members_from(d("2026-01-09"))


def test_hand_entered_tickers_are_stripped_and_upper_cased(tmp_path):
    securities = [(t.lower(), n, s) for t, n, s in SECURITIES]
    spells = [(t.lower(), a, b, c) for t, a, b, c in SPELLS]
    u = make_universe(tmp_path, securities=securities, spells=spells)
    assert u.members_on(d("2026-01-09")) == ["A.JK", "B.JK", "C.JK"]
    assert u.sector_of("A.JK") == "banking"


def test_a_ticker_without_the_jk_suffix_is_rejected(tmp_path):
    spells = [("B", *SPELLS[1][1:])] + SPELLS[:1] + SPELLS[2:]
    with pytest.raises(UniverseError, match=r"lq45_membership.csv row 2.*\.JK"):
        make_universe(tmp_path, spells=spells)
    securities = SECURITIES + [("BBCA", "Bank", "banking")]
    with pytest.raises(UniverseError, match=r"securities.csv row 7.*\.JK"):
        make_universe(tmp_path, securities=securities)


def test_latest_effective_is_the_last_review_rows_effective_date(tmp_path):
    assert make_universe(tmp_path).latest_effective() == d("2026-01-12")


def test_latest_effective_counts_a_review_that_changed_nothing(tmp_path):
    reviews = REVIEWS + [("2026-02-02", "2026-01-26", "IDX-3", "")]
    assert make_universe(tmp_path, reviews=reviews).latest_effective() == d("2026-02-02")


# ── A running process sees edits to data/universe/ (I1) ─────────────────────

@pytest.fixture
def live_root(monkeypatch, tmp_path):
    """``get_universe`` pointed at a synthetic root, its process cache cleared."""
    make_universe(tmp_path)
    monkeypatch.setattr(universe, "DEFAULT_ROOT", tmp_path)
    monkeypatch.setattr(universe, "INDEX_SIZE", 3)
    universe.reset_universe_cache()
    yield tmp_path
    universe.reset_universe_cache()


def test_get_universe_reloads_after_a_file_changes_on_disk(live_root):
    first = universe.get_universe()
    assert first.latest_effective() == d("2026-01-12")
    # An operator records a review that changed nothing, as update_universe does.
    make_universe(live_root, reviews=REVIEWS + [("2026-01-19", "2026-01-12", "IDX-3", "")])
    second = universe.get_universe()
    assert second is not first
    assert second.latest_effective() == d("2026-01-19")
    assert universe.get_universe() is second          # unchanged files: no reload


def test_a_bad_edit_keeps_the_previous_universe_and_logs_one_error(live_root, caplog):
    import logging
    first = universe.get_universe()
    (live_root / "lq45_membership.csv").write_text("ticker,start,end,source\n")
    with caplog.at_level(logging.ERROR, logger="universe"):
        assert universe.get_universe() is first
        assert universe.get_universe() is first
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1, [r.getMessage() for r in errors]
    assert "lq45_membership.csv" in errors[0].getMessage()
    assert "previous" in errors[0].getMessage()
    # Repairing the file is picked up on the next call.
    make_universe(live_root, reviews=REVIEWS + [("2026-01-19", "2026-01-12", "IDX-3", "")])
    repaired = universe.get_universe()
    assert repaired is not first and repaired.latest_effective() == d("2026-01-19")


def test_a_missing_file_on_first_load_still_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(universe, "DEFAULT_ROOT", tmp_path)
    universe.reset_universe_cache()
    try:
        with pytest.raises(UniverseError):
            universe.get_universe()
    finally:
        universe.reset_universe_cache()


# ── members_during snaps a non-trading start forward (M6) ────────────────────

def test_members_during_a_weekend_start_excludes_the_previous_fridays_leaver(tmp_path):
    u = make_universe(tmp_path)
    # A's last member day is Friday 2026-01-09; a window opening on Saturday
    # 2026-01-10 begins with Monday's session, when A is no longer a member.
    assert u.members_during(d("2026-01-10"), d("2026-01-13")) == ["B.JK", "C.JK", "D.JK"]
    # A window that ends on a weekend still reaches back to Friday's members.
    assert u.members_during(d("2026-01-08"), d("2026-01-10")) == ["A.JK", "B.JK", "C.JK"]
