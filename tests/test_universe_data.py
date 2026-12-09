"""The committed LQ45 history under data/universe/ loads, validates and matches the
announced composition. Reads only the committed CSVs; no network."""
from datetime import date

import pytest

from universe import Universe

# LQ45 effective 18 Nov 2026 - 29 Jan 2027: IDX Peng-00218/BEI.POP/11-2026 (11 Nov 2026),
# which follows the 2 Nov 2026 review (Peng-00204, revised by Peng-00205/BEI.POP/10-2026).
LQ45_2026_11_18 = [
    "AADI", "ADMR", "ADRO", "AKRA", "AMMN", "AMRT", "ANTM", "ASII", "BBCA", "BBNI",
    "BBRI", "BBTN", "BMRI", "BRPT", "BUMI", "CPIN", "DEWA", "ELSA", "EMTK", "ERAA",
    "ESSA", "EXCL", "GGRM", "GOTO", "HRTA", "ICBP", "INCO", "INDF", "INDY", "INKP",
    "ISAT", "ITMG", "JPFA", "KLBF", "MBMA", "MDKA", "MEDC", "PGAS", "PTBA", "PWON",
    "SMGR", "TLKM", "UNTR", "UNVR", "WIFI",
]


@pytest.fixture(scope="module")
def lq45():
    return Universe.load(index_size=45)


def test_current_composition_matches_announcement(lq45):
    assert len(LQ45_2026_11_18) == 45
    assert lq45.members_on(date(2026, 11, 18)) == sorted(f"{c}.JK" for c in LQ45_2026_11_18)


def test_goto_is_a_member_after_the_incidental_review(lq45):
    assert lq45.is_member("GOTO.JK", date(2026, 11, 23))


def test_mapi_left_the_day_before_the_incidental_review(lq45):
    assert lq45.membership("MAPI.JK")[-1].end == date(2026, 11, 17)


def test_history_covers_the_holdout_window(lq45):
    assert lq45.earliest_verified() <= date(2025, 6, 1)


def test_every_spell_names_its_source(lq45):
    spells = [s for t in lq45.all_tickers() for s in lq45.membership(t)]
    assert spells
    assert all(s.source.strip() for s in spells)
