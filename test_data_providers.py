"""Provider parsing, fallback and throttling tests for YFinance/Secondary."""

from __future__ import annotations

import osqp_preimport  # noqa: F401 # MUST be first to prevent Windows Access Violation

import logging
import sys

import pandas as pd
import pytest

import data_cache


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


class _FakeClock:
    def __init__(self, now=1000.0):
        self.now = now
        self.sleeps = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def monotonic(self):
        return self.now


def _flat_frame(start="2024-01-02", periods=5, price=100.0):
    dates = pd.date_range(start, periods=periods, freq="B")
    return pd.DataFrame(
        {
            "Open": [price] * periods,
            "High": [price + 1] * periods,
            "Low": [price - 1] * periods,
            "Close": [price] * periods,
            "Adj Close": [price] * periods,
            "Volume": [1000.0] * periods,
            "Dividends": [0.0] * periods,
            "Stock Splits": [0.0] * periods,
        },
        index=dates,
    )


def _multi_frame(tickers, start="2024-01-02", periods=5):
    dates = pd.date_range(start, periods=periods, freq="B")
    data = {}
    for i, ticker in enumerate(tickers):
        base = 100.0 + i * 10.0
        for field, value in (
            ("Open", base),
            ("High", base + 1),
            ("Low", base - 1),
            ("Close", base),
            ("Adj Close", base),
            ("Volume", 1000.0),
            ("Dividends", 0.0),
            ("Stock Splits", 0.0),
        ):
            data[(field, ticker)] = [value] * periods
    frame = pd.DataFrame(data, index=dates)
    frame.columns = pd.MultiIndex.from_tuples(
        frame.columns, names=["Price", "Ticker"]
    )
    return frame


def _av_row(open_=100.0, high=105.0, low=99.0, close=102.0, adj=101.0, vol=1000.0):
    return {
        "1. open": str(open_),
        "2. high": str(high),
        "3. low": str(low),
        "4. close": str(close),
        "5. adjusted close": str(adj),
        "6. volume": str(vol),
    }


# ─── YFinanceProvider ───────────────────────────────────────────────────────


def test_yfinance_batch_success_suppresses_noise_and_restores_loggers(
    monkeypatch, capsys, caplog
):
    yf_logger = logging.getLogger("yfinance")
    child_logger = logging.getLogger("yfinance.test_child")
    monkeypatch.setattr(yf_logger, "level", logging.WARNING)
    monkeypatch.setattr(child_logger, "level", logging.ERROR)
    monkeypatch.setattr(child_logger, "propagate", False)
    monkeypatch.setattr(child_logger, "disabled", False)
    calls = []
    batch = _multi_frame(["AAA.NS", "BBB.NS"])

    def fake_download(tickers, **kwargs):
        calls.append((list(tickers), kwargs))
        assert yf_logger.level > logging.CRITICAL
        assert child_logger.level > logging.CRITICAL
        assert child_logger.propagate is False
        print("noisy stdout")
        print("noisy stderr", file=sys.stderr)
        return batch

    monkeypatch.setattr(data_cache.yf, "download", fake_download)
    provider = data_cache.YFinanceProvider()

    with caplog.at_level(logging.DEBUG, logger="data_cache"):
        result = provider.download(
            ["AAA.NS", "BBB.NS"], "2024-01-01", "2024-01-10"
        )

    assert result is not None
    pd.testing.assert_frame_equal(result, batch)
    assert calls == [
        (
            ["AAA.NS", "BBB.NS"],
            {
                "start": "2024-01-01",
                "end": "2024-01-10",
                "progress": False,
                "auto_adjust": False,
                "actions": True,
            },
        )
    ]
    captured = capsys.readouterr()
    assert "noisy stdout" not in captured.out
    assert "noisy stderr" not in captured.err
    assert "Suppressed" in caplog.text
    assert yf_logger.level == logging.WARNING
    assert child_logger.level == logging.ERROR
    assert child_logger.propagate is False


def test_yfinance_batch_failure_returns_none(monkeypatch, caplog):
    def failing_download(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(data_cache.yf, "download", failing_download)
    provider = data_cache.YFinanceProvider()

    with caplog.at_level(logging.WARNING):
        result = provider.download(
            ["AAA.NS", "BBB.NS"], "2024-01-01", "2024-01-10"
        )

    assert result is None
    assert "yfinance batch download failed" in caplog.text


def test_yfinance_empty_batch_falls_back_to_individual(monkeypatch):
    calls = []

    def fake_download(tickers, **kwargs):
        calls.append(list(tickers))
        if len(tickers) > 1:
            return pd.DataFrame()
        price = 100.0 if tickers[0] == "AAA.NS" else 200.0
        return _flat_frame(price=price)

    monkeypatch.setattr(data_cache.yf, "download", fake_download)
    provider = data_cache.YFinanceProvider()

    result = provider.download(
        ["AAA.NS", "BBB.NS"], "2024-01-01", "2024-01-10"
    )

    assert result is not None
    assert calls == [
        ["AAA.NS", "BBB.NS"],
        ["AAA.NS"],
        ["BBB.NS"],
    ]
    assert result.columns.names == ["Ticker", "Price"]
    assert result[("AAA.NS", "Close")].tolist() == [100.0] * 5
    assert result[("BBB.NS", "Close")].tolist() == [200.0] * 5
    assert result[("AAA.NS", "Adj Close")].tolist() == [100.0] * 5
    assert result[("BBB.NS", "Volume")].tolist() == [1000.0] * 5


def test_yfinance_flat_batch_columns_retried_individually(
    monkeypatch, caplog
):
    calls = []

    def fake_download(tickers, **kwargs):
        calls.append(list(tickers))
        if len(tickers) > 1:
            return _flat_frame(price=100.0)
        price = 100.0 if tickers[0] == "AAA.NS" else 200.0
        return _flat_frame(price=price)

    monkeypatch.setattr(data_cache.yf, "download", fake_download)
    provider = data_cache.YFinanceProvider()

    with caplog.at_level(logging.WARNING):
        result = provider.download(
            ["AAA.NS", "BBB.NS"], "2024-01-01", "2024-01-10"
        )

    assert result is not None
    assert "flat columns" in caplog.text
    assert calls == [
        ["AAA.NS", "BBB.NS"],
        ["AAA.NS"],
        ["BBB.NS"],
    ]
    assert result[("AAA.NS", "Close")].tolist() == [100.0] * 5
    assert result[("BBB.NS", "Close")].tolist() == [200.0] * 5


def test_yfinance_single_ticker_returns_frame_or_empty(monkeypatch):
    flat = _flat_frame()
    monkeypatch.setattr(data_cache.yf, "download", lambda *a, **k: flat)
    provider = data_cache.YFinanceProvider()

    result = provider.download(["AAA.NS"], "2024-01-01", "2024-01-10")
    assert result is not None
    pd.testing.assert_frame_equal(result, flat)

    monkeypatch.setattr(data_cache.yf, "download", lambda *a, **k: pd.DataFrame())
    empty = provider.download(["AAA.NS"], "2024-01-01", "2024-01-10")
    assert empty is not None
    assert empty.empty


def test_yfinance_individual_all_empty_returns_empty_batch(monkeypatch):
    calls = []

    def fake_download(tickers, **kwargs):
        calls.append(list(tickers))
        return pd.DataFrame()

    monkeypatch.setattr(data_cache.yf, "download", fake_download)
    provider = data_cache.YFinanceProvider()

    result = provider.download(
        ["AAA.NS", "BBB.NS"], "2024-01-01", "2024-01-10"
    )

    assert result is not None
    assert result.empty
    assert calls == [
        ["AAA.NS", "BBB.NS"],
        ["AAA.NS"],
        ["BBB.NS"],
    ]


# ─── SecondaryProvider ──────────────────────────────────────────────────────


def test_secondary_provider_skips_without_api_key(monkeypatch):
    monkeypatch.delenv("FALLBACK_API_KEY", raising=False)
    monkeypatch.delenv("FALLBACK_MIN_INTERVAL_SEC", raising=False)
    monkeypatch.setattr(
        data_cache.requests,
        "get",
        lambda *args, **kwargs: pytest.fail("HTTP call made without API key"),
    )

    provider = data_cache.SecondaryProvider()

    assert provider.api_key == ""
    assert provider.min_interval == 12.0
    result = provider.download(["AAA.NS"], "2024-01-01", "2024-01-10")
    assert result is None


def test_secondary_provider_maps_symbols():
    assert data_cache.SecondaryProvider._map_symbol("^NSEI") == "^NSEI"
    assert data_cache.SecondaryProvider._map_symbol("RELIANCE.NS") == (
        "RELIANCE.NSE"
    )
    assert data_cache.SecondaryProvider._map_symbol("TCS") == "TCS.NSE"


def test_secondary_provider_parses_single_ticker_and_filters_dates(
    monkeypatch,
):
    uses = []
    payload = {
        "Time Series (Daily)": {
            "2023-12-29": _av_row(close=90.0, adj=90.0),
            "2024-01-02": _av_row(close=102.0, adj=101.0, vol=1000.0),
            "2024-01-03": _av_row(close=103.0, adj=102.0, vol=2000.0),
            "2024-01-04": _av_row(close=104.0, adj=103.0, vol=3000.0),
        }
    }

    def fake_get(url, params=None, timeout=None):
        uses.append((url, dict(params), timeout))
        return _FakeResponse(payload=payload)

    monkeypatch.setenv("FALLBACK_API_KEY", "AVKEY")
    monkeypatch.setenv("FALLBACK_MIN_INTERVAL_SEC", "0")
    monkeypatch.setattr(data_cache.requests, "get", fake_get)
    provider = data_cache.SecondaryProvider()

    result = provider.download(["RELIANCE.NS"], "2024-01-01", "2024-01-04")

    assert result is not None
    assert list(result.index) == [
        pd.Timestamp("2024-01-02"),
        pd.Timestamp("2024-01-03"),
    ]
    assert result["Close"].tolist() == [102.0, 103.0]
    assert result["Adj Close"].tolist() == [101.0, 102.0]
    assert result["Volume"].tolist() == [1000.0, 2000.0]
    assert result["Dividends"].tolist() == [0.0, 0.0]
    assert result["Stock Splits"].tolist() == [0.0, 0.0]
    assert uses == [
        (
            data_cache.SecondaryProvider._URL,
            {
                "function": "TIME_SERIES_DAILY_ADJUSTED",
                "symbol": "RELIANCE.NSE",
                "outputsize": "full",
                "apikey": "AVKEY",
            },
            20,
        )
    ]


def test_secondary_provider_partial_failure_redacts_api_key(
    monkeypatch, caplog
):
    def fake_get(url, params=None, timeout=None):
        if params["symbol"] == "BAD.NSE":
            raise data_cache.requests.RequestException(
                "boom for https://www.alphavantage.co/query?"
                "function=TIME_SERIES_DAILY_ADJUSTED&symbol=BAD.NSE"
                "&apikey=SECRET_AV_KEY"
            )
        return _FakeResponse(
            payload={
                "Time Series (Daily)": {
                    "2024-01-02": _av_row(close=100.0, adj=100.0)
                }
            }
        )

    monkeypatch.setenv("FALLBACK_API_KEY", "SECRET_AV_KEY")
    monkeypatch.setenv("FALLBACK_MIN_INTERVAL_SEC", "0")
    monkeypatch.setattr(data_cache.requests, "get", fake_get)
    provider = data_cache.SecondaryProvider()

    with caplog.at_level(logging.WARNING):
        result = provider.download(
            ["BAD.NS", "GOOD.NS"], "2024-01-01", "2024-01-10"
        )

    assert result is not None
    assert ("GOOD.NS", "Close") in result.columns
    assert result[("GOOD.NS", "Close")].tolist() == [100.0]
    assert "BAD.NS fetch failed" in caplog.text
    assert "apikey=***" in caplog.text
    assert "SECRET_AV_KEY" not in caplog.text


def test_secondary_provider_invalid_payloads_return_none(monkeypatch, caplog):
    payloads = [
        {"Note": "rate limit reached"},
        {"Information": "premium endpoint"},
        {"Error Message": "Invalid API call"},
        {},
    ]
    calls = []

    def fake_get(url, params=None, timeout=None):
        calls.append(params["symbol"])
        return _FakeResponse(payload=payloads.pop(0))

    monkeypatch.setenv("FALLBACK_API_KEY", "KEY")
    monkeypatch.setenv("FALLBACK_MIN_INTERVAL_SEC", "0")
    monkeypatch.setattr(data_cache.requests, "get", fake_get)
    provider = data_cache.SecondaryProvider()

    with caplog.at_level(logging.WARNING):
        result = provider.download(
            ["AAA.NS", "BBB.NS", "CCC.NS", "DDD.NS"],
            "2024-01-01",
            "2024-01-10",
        )

    assert result is None
    assert calls == ["AAA.NSE", "BBB.NSE", "CCC.NSE", "DDD.NSE"]
    assert "Rate-limit/notice for AAA.NSE" in caplog.text
    assert "Rate-limit/notice for BBB.NSE" in caplog.text
    assert "Invalid payload for CCC.NSE: Invalid API call" in caplog.text
    assert "Invalid payload for DDD.NSE: empty time series" in caplog.text


def test_secondary_provider_filters_all_out_of_range_rows(monkeypatch):
    monkeypatch.setattr(
        data_cache.requests,
        "get",
        lambda *args, **kwargs: _FakeResponse(
            payload={"Time Series (Daily)": {"2020-01-01": _av_row()}}
        ),
    )
    provider = data_cache.SecondaryProvider()

    assert (
        provider._download_single("AAA.NSE", "KEY", "2024-01-01", "2024-12-31")
        is None
    )


def test_secondary_provider_enforces_min_interval_and_returns_multiindex(
    monkeypatch,
):
    clock = _FakeClock(now=1000.0)
    monkeypatch.setenv("FALLBACK_API_KEY", "KEY")
    monkeypatch.setenv("FALLBACK_MIN_INTERVAL_SEC", "12")
    monkeypatch.setattr(data_cache, "time", clock)
    monkeypatch.setattr(
        data_cache.requests,
        "get",
        lambda *args, **kwargs: _FakeResponse(
            payload={
                "Time Series (Daily)": {
                    "2024-01-02": _av_row(close=100.0, adj=100.0)
                }
            }
        ),
    )
    provider = data_cache.SecondaryProvider()

    result = provider.download(
        ["AAA.NS", "BBB.NS"], "2024-01-01", "2024-01-10"
    )

    assert result is not None
    assert clock.sleeps == [pytest.approx(12.0)]
    assert ("AAA.NS", "Close") in result.columns
    assert ("BBB.NS", "Close") in result.columns
    assert result[("AAA.NS", "Close")].tolist() == [100.0]
    assert result[("BBB.NS", "Close")].tolist() == [100.0]


def test_redact_secrets_strips_query_credentials():
    text = (
        "https://x/query?function=X&apikey=ABC123&symbol=Y "
        "https://y/?token=ZZZ&api_key=KEY1&access_token=KEY2"
    )

    redacted = data_cache._redact_secrets(text)

    for secret in ("ABC123", "ZZZ", "KEY1", "KEY2"):
        assert secret not in redacted
    assert "apikey=***" in redacted
    assert "token=***" in redacted
    assert "api_key=***" in redacted
    assert "access_token=***" in redacted


def test_build_provider_chain_orders_enabled_providers(monkeypatch):
    monkeypatch.setenv("GROWW_API_TOKEN", "groww-token")
    monkeypatch.setenv("FALLBACK_API_KEY", "fallback-key")
    monkeypatch.setenv("FALLBACK_MIN_INTERVAL_SEC", "0")

    chain = data_cache._build_provider_chain()
    for provider in chain:
        close = getattr(provider, "close", None)
        if callable(close):
            close()

    assert [type(provider) for provider in chain] == [
        data_cache.GrowwProvider,
        data_cache.YFinanceProvider,
        data_cache.SecondaryProvider,
    ]

    monkeypatch.delenv("GROWW_API_TOKEN")
    monkeypatch.delenv("FALLBACK_API_KEY")

    yf_only = data_cache._build_provider_chain()

    assert [type(provider) for provider in yf_only] == [
        data_cache.YFinanceProvider
    ]
