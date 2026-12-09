"""The news fetcher talks to newsdata.io: one request per ticker, key in a header,
and one distinct reason string per failure mode.

``requests.get`` is replaced throughout; nothing here touches the network.
"""

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import news_sentiment  # noqa: E402

KEY = "sekret-test-key-123"


class _Resp:
    def __init__(self, status_code=200, payload=None, headers=None, bad_json=False):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.headers = headers or {}
        self._bad_json = bad_json

    def json(self):
        if self._bad_json:
            raise ValueError("Expecting value: line 1 column 1 (char 0)")
        return self._payload


class _Analyzer:
    def polarity_scores(self, text):
        _Analyzer.seen.append(text)
        return {"compound": 0.5}

    seen: list = []


def _ok(*articles):
    return {"status": "success", "totalResults": len(articles), "results": list(articles)}


def _err(code, message="nope"):
    return {"status": "error", "results": {"message": message, "code": code}}


@pytest.fixture
def news(tmp_path, monkeypatch):
    monkeypatch.setattr(news_sentiment, "CACHE_DIR", str(tmp_path / "sentiment"))
    monkeypatch.setattr(news_sentiment, "NEWSAPI_KEY", KEY)
    monkeypatch.setattr(news_sentiment, "VADER_AVAILABLE", True)
    monkeypatch.setattr(news_sentiment, "SentimentIntensityAnalyzer", _Analyzer, raising=False)
    monkeypatch.setattr(news_sentiment, "_sentiment_analyzer", None)
    _Analyzer.seen = []
    return news_sentiment


def _serve(monkeypatch, *responses):
    """Canned responses in call order (last repeats); returns the recorded calls."""
    queue = list(responses)
    calls = []

    def get(url, params=None, headers=None, timeout=None):
        calls.append({"url": url, "params": dict(params or {}), "headers": dict(headers or {}),
                      "timeout": timeout})
        r = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(r, BaseException):
            raise r
        return r

    monkeypatch.setattr(news_sentiment, "requests", types.SimpleNamespace(get=get))
    return calls


def _reason(news, monkeypatch, *responses, ticker="BBCA.JK"):
    _serve(monkeypatch, *responses)
    return news._fetch_news_with_reason(ticker)


def test_request_shape_key_in_header_only(news, monkeypatch):
    calls = _serve(monkeypatch, _Resp(200, _ok({"title": "BCA profit up"})))
    headlines, reason = news._fetch_news_with_reason("BBCA.JK")
    assert reason is None and headlines == ["BCA profit up"]
    (call,) = calls
    assert call["url"] == "https://newsdata.io/api/1/latest"
    assert call["headers"] == {"X-ACCESS-KEY": KEY}
    assert "apikey" not in {k.lower() for k in call["params"]}
    assert KEY not in call["url"] and KEY not in repr(call["params"])
    assert call["params"]["language"] == "en"
    assert call["params"]["size"] == 10
    assert "timeframe" not in call["params"]
    assert call["params"]["q"] == "Bank BCA Indonesia"


def test_one_request_per_ticker_even_when_empty(news, monkeypatch):
    calls = _serve(monkeypatch, _Resp(200, _ok()))
    news._fetch_news_with_reason("BBCA.JK")
    assert len(calls) == 1


def test_new_entrant_queries_by_company_name(news, monkeypatch):
    calls = _serve(monkeypatch, _Resp(200, _ok({"title": "x"})))
    news._fetch_news_with_reason("BUMI.JK")
    assert calls[0]["params"]["q"] == "Bumi Resources"


def test_unknown_ticker_falls_back_to_code(news, monkeypatch):
    calls = _serve(monkeypatch, _Resp(200, _ok({"title": "x"})))
    news._fetch_news_with_reason("ZZZZ.JK")
    assert calls[0]["params"]["q"] == "ZZZZ"


def test_query_truncated_to_100_chars(news, monkeypatch):
    monkeypatch.setitem(news.TICKER_KEYWORDS, "BBCA.JK", "x" * 150)
    calls = _serve(monkeypatch, _Resp(200, _ok({"title": "x"})))
    news._fetch_news_with_reason("BBCA.JK")
    assert len(calls[0]["params"]["q"]) == 100


def test_title_and_description_are_both_scored(news, monkeypatch):
    _serve(monkeypatch, _Resp(200, _ok(
        {"title": "T1", "description": "D1"},
        {"title": "T2", "description": None},
        {"title": "", "description": "D3"},
    )))
    headlines, reason = news._fetch_news_with_reason("BBCA.JK")
    assert reason is None
    assert headlines == ["T1. D1", "T2", "D3"]
    result = news.get_ticker_sentiment("BBCA.JK", force_refresh=True)
    assert result["available"] and result["n_articles"] == 3
    assert "T1. D1" in _Analyzer.seen


def test_no_key_makes_no_request(news, monkeypatch):
    monkeypatch.setattr(news_sentiment, "NEWSAPI_KEY", "")
    calls = _serve(monkeypatch, _Resp(200, _ok({"title": "x"})))
    assert news._fetch_news_with_reason("BBCA.JK") == ([], "NEWSAPI_KEY is not set")
    assert calls == []


def test_missing_vader_is_named_when_key_is_set(news, monkeypatch):
    monkeypatch.setattr(news_sentiment, "VADER_AVAILABLE", False)
    _serve(monkeypatch, _Resp(200, _ok({"title": "x"})))
    result = news.get_ticker_sentiment("BBCA.JK", force_refresh=True)
    assert result["reason"] == "vaderSentiment is not installed"


# (responses, expected substrings in the reason)
MODES = {
    "key-rejected": ([_Resp(401, _err("Unauthorized"))], ["rejected the API key", "HTTP 401"]),
    "plan": ([_Resp(403, _err("Forbidden"))], ["plan does not allow", "HTTP 403"]),
    "bad-422": ([_Resp(422, _err("UnsupportedFilter"))], ["bad request", "HTTP 422", "UnsupportedFilter"]),
    "bad-400": ([_Resp(400, _err("ParameterMissing"))], ["bad request", "HTTP 400", "ParameterMissing"]),
    "rate-limit": ([_Resp(429, _err("RateLimitExceeded"))], ["rate limit", "HTTP 429"]),
    "rate-limit-2": ([_Resp(429, _err("TooManyRequests"))], ["rate limit", "HTTP 429"]),
    "credits": ([_Resp(429, _err("ApiLimitExceeded"))], ["daily credits exhausted", "HTTP 429"]),
    "credits-2": ([_Resp(429, _err("ApiKeyLimitExceeded"))], ["daily credits exhausted", "HTTP 429"]),
    "429-unknown": ([_Resp(429, _err("Whatever"))], ["HTTP 429", "unrecognised", "Whatever"]),
    "429-no-body": ([_Resp(429, bad_json=True)], ["HTTP 429", "unrecognised"]),
    "other-status": ([_Resp(503, bad_json=True)], ["HTTP 503"]),
    "exception": ([ConnectionError("refused")], ["request failed", "ConnectionError"]),
    "bad-json": ([_Resp(200, bad_json=True)], ["unparseable JSON"]),
    "error-in-200": ([_Resp(200, _err("Oops"))], ["error in a 200", "Oops"]),
    "no-articles": ([_Resp(200, _ok())], ["no articles", "HTTP 200"]),
    "no-usable-titles": ([_Resp(200, _ok({"title": "", "description": ""}))], ["no articles"]),
}


@pytest.mark.parametrize("name", MODES)
def test_each_failure_mode_has_its_own_reason(news, monkeypatch, name):
    responses, needles = MODES[name]
    headlines, reason = _reason(news, monkeypatch, *responses)
    assert headlines == []
    assert reason is not None
    for needle in needles:
        assert needle in reason, (name, reason)
    assert KEY not in reason


def test_reasons_are_pairwise_distinct(news, monkeypatch):
    seen = {}
    for name, (responses, _n) in MODES.items():
        _serve(monkeypatch, *responses)
        _h, reason = news._fetch_news_with_reason("BBCA.JK")
        seen.setdefault(reason, []).append(name)
    # The 429 code pairs and the two empty-result shapes share a reason; every other
    # mode must be unique.
    dupes = {r: n for r, n in seen.items() if len(n) > 1}
    allowed = [{"rate-limit", "rate-limit-2"}, {"credits", "credits-2"}, {"no-articles", "no-usable-titles"}]
    for names in dupes.values():
        assert set(names) in allowed or len(names) == 1, dupes


def test_retry_after_is_reported_not_slept(news, monkeypatch):
    slept = []
    monkeypatch.setattr(news_sentiment.time, "sleep", lambda s: slept.append(s))
    _h, reason = _reason(news, monkeypatch,
                         _Resp(429, _err("RateLimitExceeded"), headers={"Retry-After": "120"}))
    assert "Retry-After" in reason and "120" in reason
    assert slept == []


def test_key_never_appears_in_logs(news, monkeypatch, caplog):
    import logging
    caplog.set_level(logging.DEBUG)
    for responses, _n in MODES.values():
        _serve(monkeypatch, *responses)
        news._fetch_news_with_reason("BBCA.JK")
    assert KEY not in caplog.text


# ── What the sentiment cache keeps, and for how long (I2) ───────────────────

import json  # noqa: E402
import threading  # noqa: E402
from datetime import datetime, timedelta, timezone  # noqa: E402

T0 = datetime(2026, 12, 10, 2, 30, tzinfo=timezone.utc)


@pytest.fixture
def clock(monkeypatch):
    """The module's UTC clock, frozen at ``T0`` and advanced by hand."""
    now = {"t": T0}
    monkeypatch.setattr(news_sentiment, "_utcnow", lambda: now["t"])

    def advance(**delta):
        now["t"] = now["t"] + timedelta(**delta)

    return advance


def _cache_file(news, ticker="BBCA.JK"):
    return os.path.join(news.CACHE_DIR, f"{ticker}.json")


def test_a_missing_key_is_never_cached(news, monkeypatch, clock):
    monkeypatch.setattr(news_sentiment, "NEWSAPI_KEY", "")
    result = news.get_ticker_sentiment("BBCA.JK")
    assert result["reason"] == "NEWSAPI_KEY is not set"
    assert not os.path.exists(_cache_file(news))


def test_a_missing_vader_is_never_cached(news, monkeypatch, clock):
    monkeypatch.setattr(news_sentiment, "VADER_AVAILABLE", False)
    _serve(monkeypatch, _Resp(200, _ok({"title": "x"})))
    assert news.get_ticker_sentiment("BBCA.JK")["reason"] == "vaderSentiment is not installed"
    assert not os.path.exists(_cache_file(news))


def test_a_cached_entry_is_stamped_in_utc(news, monkeypatch, clock):
    _serve(monkeypatch, _Resp(200, _ok({"title": "x"})))
    news.get_ticker_sentiment("BBCA.JK")
    with open(_cache_file(news)) as fh:
        stored = json.load(fh)
    stamp = datetime.fromisoformat(stored["cached_at"])
    assert stamp.utcoffset() == timedelta(0)
    assert stamp == T0


@pytest.mark.parametrize("response, kept_minutes", [
    (_Resp(503, bad_json=True), 15),
    (ConnectionError("refused"), 15),
    (_Resp(200, bad_json=True), 15),
    (_Resp(429, _err("RateLimitExceeded")), 15),
    (_Resp(429, _err("RateLimitExceeded"), headers={"Retry-After": "120"}), 2),
])
def test_a_transient_failure_is_cached_briefly(news, monkeypatch, clock, response, kept_minutes):
    calls = _serve(monkeypatch, response)
    first = news.get_ticker_sentiment("BBCA.JK")
    assert first["available"] is False

    clock(minutes=kept_minutes, seconds=-1)
    again = news.get_ticker_sentiment("BBCA.JK")
    assert len(calls) == 1, "replayed from the cache inside its lifetime"
    assert again["reason"] == f"cached since 02:30 UTC: {first['reason']}"

    clock(seconds=2)
    _serve(monkeypatch, _Resp(200, _ok({"title": "recovered"})))
    fresh = news.get_ticker_sentiment("BBCA.JK")
    assert fresh["available"] is True and fresh["reason"] is None


@pytest.mark.parametrize("response, available", [
    (_Resp(200, _ok({"title": "x"})), True),
    (_Resp(200, _ok()), False),                                  # no articles
    (_Resp(429, _err("ApiLimitExceeded")), False),               # credits exhausted
])
def test_successes_no_articles_and_spent_credits_are_kept_six_hours(
        news, monkeypatch, clock, response, available):
    calls = _serve(monkeypatch, response)
    assert news.get_ticker_sentiment("BBCA.JK")["available"] is available
    clock(hours=6, seconds=-1)
    news.get_ticker_sentiment("BBCA.JK")
    assert len(calls) == 1
    clock(seconds=2)
    news.get_ticker_sentiment("BBCA.JK")
    assert len(calls) == 2


def test_a_cached_success_is_served_without_a_prefix(news, monkeypatch, clock):
    _serve(monkeypatch, _Resp(200, _ok({"title": "x"})))
    news.get_ticker_sentiment("BBCA.JK")
    clock(minutes=5)
    again = news.get_ticker_sentiment("BBCA.JK")
    assert again["available"] is True and again["reason"] is None


def test_a_naive_timestamp_from_an_older_writer_is_treated_as_expired(news, monkeypatch, clock):
    os.makedirs(news.CACHE_DIR, exist_ok=True)
    # A host in WIB wrote local wall-clock time; read as UTC it is 7 hours ahead.
    naive = (T0 + timedelta(hours=7)).replace(tzinfo=None).isoformat()
    with open(_cache_file(news), "w") as fh:
        json.dump({"ticker": "BBCA.JK", "sentiment_score": 0.0, "n_articles": 0,
                   "n_headlines": 0, "available": False, "reason": "NEWSAPI_KEY is not set",
                   "cached_at": naive}, fh)
    calls = _serve(monkeypatch, _Resp(200, _ok({"title": "x"})))
    result = news.get_ticker_sentiment("BBCA.JK")
    assert len(calls) == 1 and result["available"] is True


# ── A process-wide request budget under the free plan's limit (I3) ──────────

def _budget(news, monkeypatch):
    now = {"t": 1000.0}
    budget = news._RequestBudget(30, 15 * 60, clock=lambda: now["t"])
    monkeypatch.setattr(news, "_NEWS_BUDGET", budget)
    return now


def test_the_31st_request_in_15_minutes_is_not_sent(news, monkeypatch, clock):
    now = _budget(news, monkeypatch)
    calls = _serve(monkeypatch, _Resp(200, _ok({"title": "x"})))
    for _ in range(30):
        assert news._fetch_news_with_reason("BBCA.JK")[1] is None
    texts, reason = news._fetch_news_with_reason("BBCA.JK")
    assert len(calls) == 30
    assert texts == []
    assert reason == ("local newsdata.io budget of 30 requests per 15 minutes used; "
                      "not sent")
    now["t"] += 15 * 60
    assert news._fetch_news_with_reason("BBCA.JK")[1] is None
    assert len(calls) == 31


def test_an_unsent_request_is_not_cached(news, monkeypatch, clock):
    _budget(news, monkeypatch)
    _serve(monkeypatch, _Resp(200, _ok({"title": "x"})))
    for _ in range(30):
        news._fetch_news_with_reason("BBCA.JK")
    result = news.get_ticker_sentiment("BBRI.JK")
    assert result["available"] is False and "budget" in result["reason"]
    assert not os.path.exists(_cache_file(news, "BBRI.JK"))


def test_the_budget_holds_under_concurrent_callers(news, monkeypatch, clock):
    _budget(news, monkeypatch)
    calls = _serve(monkeypatch, _Resp(200, _ok({"title": "x"})))
    threads = [threading.Thread(target=lambda: [news._fetch_news_with_reason("BBCA.JK")
                                                for _ in range(10)]) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 30
