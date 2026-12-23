"""Deterministic unit tests for GrowwProvider (no live API token required)."""

from __future__ import annotations

import osqp_preimport  # noqa: F401 # MUST be first to prevent Windows Access Violation

import logging

import pandas as pd
import pytest

import data_cache
from data_cache import GrowwProvider


class _FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload
        self.content = b""

    def raise_for_status(self):
        if self.status_code >= 400:
            raise data_cache.requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class _FakeTime:
    def __init__(self):
        self.sleeps = []

    def sleep(self, seconds):
        self.sleeps.append(seconds)

    def time(self):
        return 0.0

    def monotonic(self):
        return 0.0


class _FakeSession:
    def __init__(self, responder=None):
        self.headers = {}
        self.get_calls = []
        self.closed = False
        self._responder = responder
        self._responses = []

    def queue(self, *responses):
        self._responses.extend(responses)

    def get(self, url, params=None, timeout=None, headers=None):
        self.get_calls.append(
            {"url": url, "params": dict(params or {}), "timeout": timeout}
        )
        if self._responder is not None:
            return self._responder(url, params or {})
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self):
        self.closed = True


def _candle(day, close=102.0, volume=1000.0):
    return [f"{day}T09:15:00+05:30", 100.0, 105.0, 99.0, close, volume]


def _success_response(candles):
    return _FakeResponse(
        200, {"status": "SUCCESS", "payload": {"candles": candles}}
    )


def _make_yf_raw(dates, data_by_ticker):
    columns = {}
    for ticker, fields in data_by_ticker.items():
        for field, values in fields.items():
            columns[(field, ticker)] = values
    frame = pd.DataFrame(columns, index=pd.DatetimeIndex(dates))
    frame.columns = pd.MultiIndex.from_tuples(
        frame.columns, names=["Price", "Ticker"]
    )
    return frame


@pytest.fixture
def fake_time(monkeypatch):
    clock = _FakeTime()
    monkeypatch.setattr(data_cache, "time", clock)
    return clock


def test_groww_get_session_sets_headers_and_context_manager_closes(monkeypatch):
    created = []

    def fake_session_factory():
        sess = _FakeSession()
        created.append(sess)
        return sess

    monkeypatch.setattr(data_cache.requests, "Session", fake_session_factory)
    provider = GrowwProvider("TOKEN123")

    session = provider._get_session()

    assert session is provider._get_session()
    assert len(created) == 1
    assert session.headers == {
        "Authorization": "Bearer TOKEN123",
        "Accept": "application/json",
        "X-API-VERSION": "1.0",
    }

    with provider as entered:
        assert entered is provider
        assert provider._session is session

    assert session.closed is True
    assert provider._session is None


def test_groww_to_groww_symbol_maps_suffixes_and_indices():
    assert GrowwProvider._to_groww_symbol("reliance.ns") == "RELIANCE"
    assert GrowwProvider._to_groww_symbol("TCS.BO") == "TCS"
    assert GrowwProvider._to_groww_symbol("INFY.BSE") == "INFY"
    assert GrowwProvider._to_groww_symbol("itc") == "ITC"
    assert GrowwProvider._to_groww_symbol("^NSEI") is None


def test_groww_download_returns_none_without_token(monkeypatch):
    monkeypatch.delenv("GROWW_API_TOKEN", raising=False)
    monkeypatch.setattr(
        data_cache.requests,
        "Session",
        lambda: pytest.fail("session must not be created without a token"),
    )

    provider = GrowwProvider()

    assert provider.api_token == ""
    assert provider.download(["RELIANCE.NS"], "2024-01-01", "2024-01-05") is None


def test_groww_token_reads_and_strips_environment(monkeypatch):
    monkeypatch.setenv("GROWW_API_TOKEN", "  env-token  ")

    provider = GrowwProvider()

    assert provider.api_token == "env-token"


def test_groww_fetch_candles_chunk_handles_http_and_payload_variants(
    fake_time, caplog
):
    session = _FakeSession()
    provider = GrowwProvider("SECRET_TOKEN")
    provider._session = session
    session.queue(
        _FakeResponse(404),
        _FakeResponse(429),
        _FakeResponse(500),
        _FakeResponse(200, {"status": "FAILURE", "payload": {}}),
        _success_response([_candle("2024-01-02")]),
        _FakeResponse(200, {"status": "SUCCESS", "payload": {"candles": "bad"}}),
        data_cache.requests.ConnectionError("boom"),
    )

    with caplog.at_level(logging.DEBUG):
        results = []
        for _ in range(7):
            results.append(
                provider._fetch_candles_chunk(
                    "RELIANCE", "2024-01-01", "2024-01-05"
                )
            )

    assert results[0] == []
    assert results[1] is data_cache._RATE_LIMITED
    assert results[2] == []
    assert results[3] == []
    assert results[4] == [_candle("2024-01-02")]
    assert results[5] == []
    assert results[6] == []

    call = session.get_calls[0]
    assert call["url"] == f"{data_cache._GROWW_BASE_URL}/historical/candles"
    assert call["timeout"] == 20
    assert call["params"] == {
        "exchange": "NSE",
        "segment": "CASH",
        "groww_symbol": "NSE-RELIANCE",
        "start_time": "2024-01-01 09:15:00",
        "end_time": "2024-01-05 15:30:00",
        "interval_in_minutes": data_cache._GROWW_DAILY_INTERVAL,
    }
    assert "SECRET_TOKEN" not in caplog.text


def test_groww_fetch_full_history_aborts_after_max_consecutive_429(
    fake_time, caplog
):
    session = _FakeSession(responder=lambda url, params: _FakeResponse(429))
    provider = GrowwProvider("SECRET_TOKEN")
    provider._session = session

    with caplog.at_level(logging.WARNING):
        df = provider._fetch_full_history(
            "RELIANCE", "2024-01-01", "2024-12-31"
        )

    assert df is None
    assert len(session.get_calls) == data_cache._MAX_RATE_LIMIT_RETRIES
    assert len(fake_time.sleeps) == data_cache._MAX_RATE_LIMIT_RETRIES - 1
    assert all(seconds > 0 for seconds in fake_time.sleeps)
    assert "hit rate-limit 5 times consecutively" in caplog.text
    assert "SECRET_TOKEN" not in caplog.text


def test_groww_fetch_full_history_retries_transient_429_and_parses(fake_time):
    session = _FakeSession()
    provider = GrowwProvider("token")
    provider._session = session
    session.queue(
        _FakeResponse(429),
        _success_response(
            [
                _candle("2024-01-02", close=101.0),
                _candle("2024-01-04", close=104.0, volume=None),
            ]
        ),
    )

    df = provider._fetch_full_history("RELIANCE", "2024-01-01", "2024-01-10")

    assert df is not None
    assert len(session.get_calls) == 2
    assert len(fake_time.sleeps) == 2
    assert fake_time.sleeps[-1] == pytest.approx(provider._GROWW_SLEEP_SECS)
    assert list(df.index) == [
        pd.Timestamp("2024-01-02"),
        pd.Timestamp("2024-01-04"),
    ]
    assert df["Close"].tolist() == [101.0, 104.0]
    assert df["Volume"].tolist() == [1000.0, 0.0]
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_groww_fetch_full_history_chunks_long_ranges(fake_time):
    def responder(url, params):
        start_date = params["start_time"].split(" ")[0]
        return _success_response([_candle(start_date, close=100.0)])

    session = _FakeSession(responder=responder)
    provider = GrowwProvider("token")
    provider._session = session

    df = provider._fetch_full_history("RELIANCE", "2020-01-01", "2024-12-31")

    assert len(session.get_calls) == 2
    first = session.get_calls[0]["params"]
    second = session.get_calls[1]["params"]
    assert first["start_time"] == "2020-01-01 09:15:00"
    first_end = pd.Timestamp("2020-01-01") + pd.Timedelta(
        days=data_cache._GROWW_CHUNK_DAYS
    )
    assert first["end_time"] == f"{first_end.strftime('%Y-%m-%d')} 15:30:00"
    second_start = first_end + pd.Timedelta(days=1)
    assert second["start_time"] == (
        f"{second_start.strftime('%Y-%m-%d')} 09:15:00"
    )
    assert second["end_time"] == "2024-12-31 15:30:00"
    assert list(df.index) == [
        pd.Timestamp("2020-01-01"),
        second_start.normalize(),
    ]


def test_groww_fetch_full_history_returns_none_for_empty_or_malformed(
    fake_time,
):
    provider = GrowwProvider("token")
    session = _FakeSession()
    provider._session = session
    session.queue(
        _success_response([]),
        _success_response([["2024-01-02", 1, 2]]),
    )

    assert (
        provider._fetch_full_history("RELIANCE", "2024-01-02", "2024-01-02")
        is None
    )
    assert (
        provider._fetch_full_history("RELIANCE", "2024-01-02", "2024-01-02")
        is None
    )


def test_groww_candles_to_rows_normalizes_timezones_and_skips_malformed():
    rows = GrowwProvider._candles_to_rows(
        [
            ["2024-01-02T09:15:00+05:30", 100, 105, 99, 101.5, 1000],
            ["2024-01-03 09:15:00", 110, 115, 109, 111.0, None],
            ["2024-01-04T04:00:00Z", 120, 125, 119, 121.0, 2000],
            ["not-a-timestamp", 1, 2, 3, 4, 5],
            ["2024-01-05", 1, 2],
            "not-a-list",
        ]
    )

    assert [row["Date"] for row in rows] == [
        pd.Timestamp("2024-01-02"),
        pd.Timestamp("2024-01-03"),
        pd.Timestamp("2024-01-04"),
    ]
    assert rows[0]["Close"] == 101.5
    assert rows[1]["Volume"] == 0.0
    assert rows[2]["Open"] == 120.0


def test_groww_adj_close_and_actions_from_yf_batches():
    provider = GrowwProvider("token")
    dates = pd.DatetimeIndex(
        ["2023-12-29", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    )
    yf_raw = _make_yf_raw(
        pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"]),
        {
            "AAA.NS": {
                "Close": [100.0, 101.0, 102.0],
                "Adj Close": [50.0, 50.5, 51.0],
                "Dividends": [0.0, 5.0, 0.0],
                "Stock Splits": [0.0, 0.0, 2.0],
            }
        },
    )
    raw_close = pd.Series([10.0, 102.0, 204.0, 306.0, 408.0], index=dates)

    adj = provider._build_adj_close_from_batches(
        raw_close, "AAA.NS", yf_raw
    )
    assert adj.tolist() == pytest.approx([5.0, 51.0, 102.0, 153.0, 204.0])

    dividends, splits = provider._extract_actions_from_batches(
        dates, "AAA.NS", yf_raw
    )
    assert dividends.tolist() == [0.0, 0.0, 5.0, 0.0, 0.0]
    assert splits.tolist() == [0.0, 0.0, 0.0, 2.0, 0.0]

    assert provider._build_adj_close_from_batches(
        raw_close, "ZZZ.NS", yf_raw
    ).equals(raw_close)
    missing_div, missing_splits = provider._extract_actions_from_batches(
        dates, "ZZZ.NS", yf_raw
    )
    assert missing_div.tolist() == [0.0] * len(dates)
    assert missing_splits.tolist() == [0.0] * len(dates)

    empty = pd.DataFrame()
    assert provider._build_adj_close_from_batches(
        raw_close, "AAA.NS", empty
    ).equals(raw_close)

    flat = pd.DataFrame(
        {"Close": [1.0, 2.0]}, index=pd.date_range("2024-01-02", periods=2)
    )
    assert provider._extract_batch_series(flat, "Close", "AAA.NS").tolist() == [
        1.0,
        2.0,
    ]
    assert provider._extract_batch_series(flat, "Missing", "AAA.NS") is None

    tz_flat = pd.DataFrame(
        {"Close": [10.0]},
        index=pd.DatetimeIndex(["2024-01-02T20:00:00Z"]),
    )
    converted = provider._extract_batch_series(tz_flat, "Close", "AAA.NS")
    assert converted.index[0] == pd.Timestamp("2024-01-03")


def test_groww_download_combines_candles_with_yf_actions(
    monkeypatch, fake_time, capsys
):
    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"])
    yf_calls = []

    def fake_yf_download(tickers, **kwargs):
        yf_calls.append((list(tickers), kwargs))
        print("Failed downloads noise")
        return _make_yf_raw(
            dates,
            {
                "RELIANCE.NS": {
                    "Close": [100.0, 100.0, 100.0],
                    "Adj Close": [50.0, 50.0, 50.0],
                    "Dividends": [0.0, 2.0, 0.0],
                    "Stock Splits": [0.0, 0.0, 0.0],
                },
                "TCS.BO": {
                    "Close": [200.0, 200.0, 200.0],
                    "Adj Close": [200.0, 200.0, 200.0],
                    "Dividends": [0.0, 0.0, 1.0],
                    "Stock Splits": [0.0, 0.0, 3.0],
                },
            },
        )

    monkeypatch.setattr(data_cache.yf, "download", fake_yf_download)

    def responder(url, params):
        symbol = params["groww_symbol"]
        if symbol == "NSE-RELIANCE":
            return _success_response(
                [
                    _candle("2024-01-02", close=102.0),
                    _candle("2024-01-03", close=104.0),
                    _candle("2024-01-04", close=106.0),
                ]
            )
        if symbol == "NSE-TCS":
            return _success_response(
                [
                    _candle("2024-01-02", close=202.0),
                    _candle("2024-01-03", close=204.0),
                    _candle("2024-01-04", close=206.0),
                ]
            )
        raise AssertionError(f"unexpected Groww symbol {symbol}")

    provider = GrowwProvider("token")
    provider._session = _FakeSession(responder=responder)

    result = provider.download(
        ["RELIANCE.NS", "^NSEI", "TCS.BO"], "2024-01-02", "2024-01-04"
    )

    assert result is not None
    assert result.columns.names == ["Ticker", "Price"]
    assert set(result.columns.get_level_values(0)) == {"RELIANCE.NS", "TCS.BO"}
    assert list(result.index) == list(dates)
    assert result[("RELIANCE.NS", "Close")].tolist() == [102.0, 104.0, 106.0]
    assert result[("RELIANCE.NS", "Adj Close")].tolist() == [51.0, 52.0, 53.0]
    assert result[("RELIANCE.NS", "Dividends")].tolist() == [0.0, 2.0, 0.0]
    assert result[("RELIANCE.NS", "Volume")].tolist() == [1000.0] * 3
    assert result[("TCS.BO", "Adj Close")].tolist() == [202.0, 204.0, 206.0]
    assert result[("TCS.BO", "Stock Splits")].tolist() == [0.0, 0.0, 3.0]
    assert result[("TCS.BO", "Dividends")].tolist() == [0.0, 0.0, 1.0]

    assert len(yf_calls) == 1
    yf_tickers, yf_kwargs = yf_calls[0]
    assert yf_tickers == ["RELIANCE.NS", "TCS.BO"]
    assert yf_kwargs["auto_adjust"] is False
    assert yf_kwargs["actions"] is True
    assert yf_kwargs["progress"] is False
    assert "Failed downloads noise" not in capsys.readouterr().out


def test_groww_download_degrades_when_yf_batch_fails(
    monkeypatch, fake_time, caplog
):
    def failing_download(*args, **kwargs):
        raise RuntimeError("yf unavailable")

    monkeypatch.setattr(data_cache.yf, "download", failing_download)
    session = _FakeSession(
        responder=lambda url, params: _success_response(
            [_candle("2024-01-02", close=102.0)]
        )
    )
    provider = GrowwProvider("token")
    provider._session = session

    with caplog.at_level(logging.WARNING):
        result = provider.download(["RELIANCE.NS"], "2024-01-02", "2024-01-02")

    assert result is not None
    assert result[("RELIANCE.NS", "Adj Close")].tolist() == [102.0]
    assert result[("RELIANCE.NS", "Dividends")].tolist() == [0.0]
    assert result[("RELIANCE.NS", "Stock Splits")].tolist() == [0.0]
    assert "YF batch fetch failed" in caplog.text


def test_groww_download_returns_none_when_no_data(monkeypatch, fake_time):
    monkeypatch.setattr(
        data_cache.yf, "download", lambda *a, **k: pd.DataFrame()
    )
    provider = GrowwProvider("token")
    provider._session = _FakeSession(
        responder=lambda url, params: _FakeResponse(404)
    )

    assert (
        provider.download(["MISSING.NS"], "2024-01-02", "2024-01-03") is None
    )

    yf_calls = []
    monkeypatch.setattr(
        data_cache.yf,
        "download",
        lambda *a, **k: yf_calls.append("yf") or pd.DataFrame(),
    )
    provider2 = GrowwProvider("token")
    provider2._session = _FakeSession(
        responder=lambda url, params: pytest.fail("no HTTP expected")
    )

    assert provider2.download(["^NSEI"], "2024-01-02", "2024-01-03") is None
    assert yf_calls == []
