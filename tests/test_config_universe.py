"""config.TICKERS / SECTORS / TICKER_SEARCH_TERMS are views of the universe."""
import config
from universe import get_universe

BUCKETS = {
    "banking", "energy_mining", "telco", "consumer",
    "infra_construction", "conglomerate_auto", "tech_other",
}


def test_config_views_match_the_universe():
    uni = get_universe()
    assert set(config.TICKERS) == set(uni.current_members())
    assert len(config.TICKERS) == 45
    flat = [t for members in config.SECTORS.values() for t in members]
    assert sorted(flat) == sorted(config.TICKERS)


def test_sectors_has_every_bucket_with_sorted_values():
    assert set(config.SECTORS) == BUCKETS
    uni = get_universe()
    for bucket, members in config.SECTORS.items():
        assert members == sorted(members)
        assert all(uni.sector_of(t) == bucket for t in members)


def test_search_terms_cover_every_known_security():
    uni = get_universe()
    assert set(config.TICKER_SEARCH_TERMS) == set(uni.all_tickers())
    assert all(config.TICKER_SEARCH_TERMS[t] == uni.name_of(t) for t in uni.all_tickers())
    assert set(config.TICKERS) <= set(config.TICKER_SEARCH_TERMS)
