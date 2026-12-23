from __future__ import annotations

import osqp_preimport  # noqa: F401 # MUST be first to prevent Windows Access Violation

import os
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

import build_historical_fallback as bhf
from log_config import load_dotenv_safe


def test_load_dotenv_safe_sets_missing_keys_only(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GROWW_API_TOKEN=token_from_file\nEXISTING_KEY=from_file\n",
        encoding="utf-8",
    )

    monkeypatch.delenv("GROWW_API_TOKEN", raising=False)
    monkeypatch.setenv("EXISTING_KEY", "already_set")

    load_dotenv_safe(env_file)

    assert os.getenv("GROWW_API_TOKEN") == "token_from_file"
    assert os.getenv("EXISTING_KEY") == "already_set"


def test_load_dotenv_safe_strips_inline_comments_from_unquoted_values(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "TOKEN=abc123 # prod token\nQUOTED='keep # inside quotes'\n",
        encoding="utf-8",
    )

    monkeypatch.delenv("TOKEN", raising=False)
    monkeypatch.delenv("QUOTED", raising=False)

    load_dotenv_safe(env_file)

    assert os.getenv("TOKEN") == "abc123"
    assert os.getenv("QUOTED") == "keep # inside quotes"


def test_parse_args_defaults_start_to_2015():
    args = bhf._parse_args([])
    assert args.start == "2015-01-01"


def test_wbm_cdx_timestamps_merges_scheme_variants_and_month_collapses(monkeypatch):
    calls = []

    class _Resp:
        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    def _fake_get(url, params=None, headers=None, timeout=None):  # noqa: ARG001
        calls.append(params["url"])
        payload_by_url = {
            "https://example.com/file.csv": [
                ["timestamp", "statuscode"],
                ["20150101120000", "200"],
                ["20150125120000", "200"],
            ],
            "http://example.com/file.csv": [
                ["timestamp", "statuscode"],
                ["20150201120000", "200"],
            ],
            "*://example.com/file.csv": [
                ["timestamp", "statuscode"],
                ["20150301120000", "200"],
                ["20150305120000", "200"],
            ],
        }
        return _Resp(payload_by_url.get(params["url"], [["timestamp", "statuscode"]]))

    monkeypatch.setattr(bhf.requests, "get", _fake_get)

    out = bhf._wbm_cdx_timestamps("https://example.com/file.csv", start_year=2015)

    assert calls == [
        "https://example.com/file.csv",
        "http://example.com/file.csv",
        "*://example.com/file.csv",
    ]
    # Month-collapse rule: earliest timestamp per month wins across scheme variants.
    # January explicitly checks 20150101 beats 20150125.
    assert out == ["20150101120000", "20150201120000", "20150301120000"]


def test_wbm_cdx_timestamps_stops_on_repeated_resume_key(monkeypatch, caplog):
    import logging

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return [
                ["timestamp", "statuscode"],
                ["20150101120000", "200"],
                ["RESUMEKEY"],
            ]

    calls = {"n": 0}

    def _fake_get(url, params=None, headers=None, timeout=None):
        calls["n"] += 1
        if calls["n"] > 20:
            raise RuntimeError("pagination did not terminate")
        return _Resp()

    monkeypatch.setattr(bhf.requests, "get", _fake_get)
    monkeypatch.setattr(bhf.time, "sleep", lambda *args, **kwargs: None)

    with caplog.at_level(logging.WARNING):
        out = bhf._wbm_cdx_timestamps(
            "https://example.com/file.csv", start_year=2015
        )

    assert calls["n"] <= 12
    assert "repeated resumeKey" in caplog.text
    assert out == ["20150101120000"]


def test_import_does_not_configure_runtime_or_logging(monkeypatch):
    import importlib
    import logging

    calls = []
    monkeypatch.setattr(
        logging,
        "basicConfig",
        lambda *args, **kwargs: calls.append("basicConfig"),
    )
    try:
        import dotenv
    except ImportError:
        pass
    else:
        monkeypatch.setattr(
            dotenv,
            "load_dotenv",
            lambda *args, **kwargs: calls.append("load_dotenv"),
        )
    import log_config

    monkeypatch.setattr(
        log_config,
        "load_dotenv_safe",
        lambda *args, **kwargs: calls.append("load_dotenv_safe"),
    )

    importlib.reload(bhf)

    assert calls == []


# ─── Helpers for fallback-builder coverage ───────────────────────────────────


class _FakeResp:
    def __init__(self, status_code=200, payload=None, content=b""):
        self.status_code = status_code
        self._payload = payload
        self.content = content if isinstance(content, bytes) else str(content).encode()

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    target = tmp_path / "data"
    monkeypatch.setattr(bhf, "DATA_DIR", target)
    return target


@pytest.fixture
def fake_sleep(monkeypatch):
    sleeps = []
    monkeypatch.setattr(
        bhf, "time", SimpleNamespace(sleep=lambda seconds: sleeps.append(seconds))
    )
    return sleeps


def _valid_trading_days():
    idx = pd.date_range("2020-01-01", periods=450, freq="B")
    return pd.DataFrame(
        {
            "AAA.NS": list(range(1, 451)),
            "BBB.NS": [0] * 100 + list(range(1, 351)),
        },
        index=idx,
    )


# ─── Fetch helpers ──────────────────────────────────────────────────────────


def test_fetch_with_retry_recovers_after_connection_error(
    monkeypatch, fake_sleep
):
    responses = [
        _FakeResp(status_code=500),
        requests.ConnectionError("down"),
        _FakeResp(status_code=200, content=b"x" * 200),
    ]

    def fake_get(*args, **kwargs):
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    session = SimpleNamespace(get=fake_get)
    invalidated = []
    monkeypatch.setattr(bhf, "_get_nse_session", lambda: session)
    monkeypatch.setattr(
        bhf, "_invalidate_nse_session", lambda: invalidated.append(True)
    )

    resp = bhf._fetch_with_retry("https://example.com/x", retries=3, delay=0.1)

    assert resp.status_code == 200
    assert invalidated == [True]
    assert len(fake_sleep) == 2


def test_fetch_with_retry_returns_none_after_exhausting_retries(
    monkeypatch, fake_sleep
):
    session = SimpleNamespace(get=lambda *a, **k: _FakeResp(status_code=503))
    monkeypatch.setattr(bhf, "_get_nse_session", lambda: session)

    assert bhf._fetch_with_retry("https://example.com/x", retries=2) is None
    assert len(fake_sleep) == 1


def test_wbm_fetch_csv_retries_after_http_failure(monkeypatch, fake_sleep):
    responses = [
        _FakeResp(status_code=500),
        _FakeResp(status_code=200, content=b"Symbol,Series,Name\nAAA,EQ,Alpha\n"),
    ]
    calls = []

    def fake_get(url, headers=None, timeout=None):
        calls.append(url)
        return responses.pop(0)

    monkeypatch.setattr(bhf.requests, "get", fake_get)

    df = bhf._wbm_fetch_csv("20200101120000", "https://example.com/x.csv")

    assert df is not None
    assert df["Symbol"].tolist() == ["AAA"]
    expected_url = (
        "https://web.archive.org/web/20200101120000if_/"
        "https://example.com/x.csv"
    )
    assert calls == [expected_url, expected_url]
    assert fake_sleep == [2.0]


def test_wbm_fetch_csv_rejects_unusable_content(monkeypatch, fake_sleep):
    monkeypatch.setattr(
        bhf.requests,
        "get",
        lambda *a, **k: _FakeResp(
            status_code=200, content=b"Symbol,Name\nAAA,Alpha\n"
        ),
    )

    assert bhf._wbm_fetch_csv("ts", "https://example.com/x.csv", retries=2) is None
    assert fake_sleep == [2.0]


def test_symbols_from_nse_csv_uses_known_column_and_dedupes():
    df = pd.DataFrame(
        {
            " nse symbol ": ["reliance", "TCS", "RELIANCE", "", "SYMBOL"],
            "Company": ["A", "B", "C", "D", "E"],
        }
    )

    assert bhf._symbols_from_nse_csv(df) == ["RELIANCE.NS", "TCS.NS"]


def test_symbols_from_nse_csv_fallback_regex_requires_repeated_tokens():
    df = pd.DataFrame(
        {
            "Company": ["AAA Limited", "BBB", "CCC"],
            "Code": ["AAA", "AAA", "BBB"],
            "Other": ["BBB", "ZZZ", "ZZZ"],
        }
    )

    assert bhf._symbols_from_nse_csv(df) == [
        "AAA.NS",
        "BBB.NS",
        "ZZZ.NS",
    ]


# ─── Wayback snapshot collection ─────────────────────────────────────────────


def test_fetch_nifty500_wayback_merges_urls_and_skips_existing_dates(
    monkeypatch, fake_sleep
):
    urls = list(bhf._NSE_N500_CSV_URLS)
    cdx_calls = []
    timestamps = {
        urls[0]: ["20150101120000", "20150201120000"],
        urls[1]: ["20150101120000", "20150301120000"],
        urls[2]: [],
    }

    def fake_cdx(url, start_year=2015):
        cdx_calls.append((url, start_year))
        return timestamps[url]

    fetch_calls = []

    def fake_fetch(ts, url, retries=3):
        fetch_calls.append((ts, url))
        ticker = {
            "20150101120000": "aaa",
            "20150201120000": "bbb",
            "20150301120000": "ccc",
        }[ts]
        return pd.DataFrame({"Symbol": [ticker]})

    monkeypatch.setattr(bhf, "_wbm_cdx_timestamps", fake_cdx)
    monkeypatch.setattr(bhf, "_wbm_fetch_csv", fake_fetch)

    snapshots, ok = bhf.fetch_nifty500_wayback(start_year=2019)

    assert cdx_calls == [(url, 2019) for url in urls]
    assert fetch_calls == [
        ("20150101120000", urls[0]),
        ("20150201120000", urls[0]),
        ("20150301120000", urls[1]),
    ]
    assert snapshots == [
        ("2015-01-01", ["AAA.NS"]),
        ("2015-02-01", ["BBB.NS"]),
        ("2015-03-01", ["CCC.NS"]),
    ]
    assert ok is True
    assert fake_sleep


def test_fetch_nifty500_wayback_marks_sparse_archive_unsuccessful(
    monkeypatch, fake_sleep
):
    urls = list(bhf._NSE_N500_CSV_URLS)

    def fake_cdx(url, start_year=2015):
        return ["20150101120000", "20150201120000"] if url == urls[0] else []

    def fake_fetch(ts, url, retries=3):
        if ts == "20150101120000":
            return None
        return pd.DataFrame({"Symbol": ["BBB"]})

    monkeypatch.setattr(bhf, "_wbm_cdx_timestamps", fake_cdx)
    monkeypatch.setattr(bhf, "_wbm_fetch_csv", fake_fetch)

    snapshots, ok = bhf.fetch_nifty500_wayback()

    assert snapshots == [("2015-02-01", ["BBB.NS"])]
    assert ok is False


def test_fetch_nifty500_wayback_returns_empty_when_no_snapshots_found(
    monkeypatch, fake_sleep
):
    monkeypatch.setattr(bhf, "_wbm_cdx_timestamps", lambda url, start_year=2015: [])

    snapshots, ok = bhf.fetch_nifty500_wayback()

    assert snapshots == []
    assert ok is False


def test_build_parquet_from_wayback_writes_parquet_and_csv(data_dir):
    snapshots = [
        ("2020-01-01", ["BBB.NS", "AAA.NS", "AAA.NS"]),
        ("2020-01-01", ["CCC.NS"]),
        ("2020-04-01", ["AAA.NS"]),
        ("not-a-date", ["ZZZ.NS"]),
    ]

    path = bhf.build_parquet_from_wayback("nifty500", snapshots)

    assert path == data_dir / "historical_nifty500.parquet"
    df = pd.read_parquet(path)
    assert list(df.columns) == ["tickers"]
    assert df.index.name == "date"
    assert isinstance(df.index, pd.DatetimeIndex)
    assert list(df.index) == [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-04-01")]
    assert list(df.loc[pd.Timestamp("2020-01-01"), "tickers"]) == [
        "AAA.NS",
        "BBB.NS",
        "CCC.NS",
    ]
    assert list(df.loc[pd.Timestamp("2020-04-01"), "tickers"]) == ["AAA.NS"]

    csv = pd.read_csv(data_dir / "historical_nifty500.csv")
    assert list(csv.columns) == ["date", "ticker"]
    assert csv["date"].tolist() == [
        "2020-01-01",
        "2020-01-01",
        "2020-01-01",
        "2020-04-01",
    ]
    assert csv["ticker"].tolist() == ["AAA.NS", "BBB.NS", "CCC.NS", "AAA.NS"]


# ─── Current constituent fetchers ────────────────────────────────────────────


def test_fetch_nifty500_current_parses_and_normalizes(monkeypatch):
    calls = []

    def fake_fetch_nse_csv(url, timeout=None, headers=None, session=None):
        calls.append(url)
        syms = [f"sym{i}" for i in range(120)] + ["sym0", "REL.NS"]
        return pd.DataFrame({" symbol ": syms})

    monkeypatch.setattr(bhf, "_get_nse_session", lambda: object())
    monkeypatch.setattr(bhf, "fetch_nse_csv", fake_fetch_nse_csv)

    out = bhf.fetch_nifty500_current()

    assert calls == [bhf.NSE_SOURCES["nifty500"][0]]
    assert len(out) == 121
    assert out == sorted(out)
    assert "SYM0.NS" in out
    assert "REL.NS" in out


def test_fetch_nifty500_current_retries_next_url_and_enforces_minimum(
    monkeypatch,
):
    urls = list(bhf.NSE_SOURCES["nifty500"])
    calls = []

    def fake_fetch_nse_csv(url, timeout=None, headers=None, session=None):
        calls.append(url)
        if url == urls[0]:
            return pd.DataFrame({"SYMBOL": [f"S{i}" for i in range(50)]})
        return pd.DataFrame({"Ticker": [f"T{i}" for i in range(100)]})

    monkeypatch.setattr(bhf, "_get_nse_session", lambda: object())
    monkeypatch.setattr(bhf, "fetch_nse_csv", fake_fetch_nse_csv)

    out = bhf.fetch_nifty500_current()

    assert calls == urls
    assert len(out) == 100
    assert all(sym.endswith(".NS") for sym in out)
    assert out == sorted(out)


def test_fetch_nifty500_current_invalidates_session_and_returns_empty(
    monkeypatch,
):
    urls = list(bhf.NSE_SOURCES["nifty500"])
    invalidated = []

    def fake_fetch_nse_csv(url, timeout=None, headers=None, session=None):
        if url == urls[0]:
            raise requests.ConnectionError("connection dropped")
        raise ValueError("bad csv")

    monkeypatch.setattr(bhf, "_get_nse_session", lambda: object())
    monkeypatch.setattr(bhf, "fetch_nse_csv", fake_fetch_nse_csv)
    monkeypatch.setattr(
        bhf, "_invalidate_nse_session", lambda: invalidated.append(True)
    )

    assert bhf.fetch_nifty500_current() == []
    assert invalidated == [True]


def test_fetch_nse_total_current_filters_eq_and_normalizes(monkeypatch):
    rows = [{"SYMBOL": f"eq{i}", "SERIES": "EQ"} for i in range(500)]
    rows += [
        {"SYMBOL": "be1", "SERIES": "BE"},
        {"SYMBOL": "eq0", "SERIES": "EQ"},
    ]
    monkeypatch.setattr(bhf, "_get_nse_session", lambda: object())
    monkeypatch.setattr(
        bhf,
        "fetch_nse_csv",
        lambda url, timeout=None, headers=None, session=None: pd.DataFrame(rows),
    )

    out = bhf.fetch_nse_total_current()

    assert len(out) == 500
    assert "EQ0.NS" in out
    assert "BE1.NS" not in out
    assert out == sorted(out)


def test_fetch_nse_total_current_falls_back_and_enforces_threshold(
    monkeypatch,
):
    urls = ["https://example.com/one.csv", "https://example.com/two.csv"]
    monkeypatch.setitem(bhf.NSE_SOURCES, "nse_total", urls)
    calls = []
    invalidated = []

    def fake_fetch_nse_csv(url, timeout=None, headers=None, session=None):
        calls.append(url)
        if url == urls[0]:
            raise requests.ConnectionError("connection dropped")
        return pd.DataFrame(
            {"SYMBOL": [f"s{i}" for i in range(500)], "SERIES": ["EQ"] * 500}
        )

    monkeypatch.setattr(bhf, "_get_nse_session", lambda: object())
    monkeypatch.setattr(bhf, "fetch_nse_csv", fake_fetch_nse_csv)
    monkeypatch.setattr(
        bhf, "_invalidate_nse_session", lambda: invalidated.append(True)
    )

    out = bhf.fetch_nse_total_current()

    assert calls == urls
    assert invalidated == [True]
    assert len(out) == 500


def test_fetch_nse_total_current_returns_empty_when_all_fail(monkeypatch):
    monkeypatch.setattr(bhf, "_get_nse_session", lambda: object())
    monkeypatch.setattr(
        bhf,
        "fetch_nse_csv",
        lambda url, timeout=None, headers=None, session=None: pd.DataFrame(
            {"SYMBOL": ["ONLY.NS"], "SERIES": ["EQ"]}
        ),
    )

    assert bhf.fetch_nse_total_current() == []


# ─── Volume-gate parquet/CSV builders ───────────────────────────────────────


def test_compute_vol_gate_snapshots_requires_end_date():
    valid = _valid_trading_days()
    with pytest.raises(ValueError, match="end_date is required"):
        bhf._compute_vol_gate_snapshots(valid, 20, "2020-01-01", end_date=None)


def test_build_parquet_writes_volume_gated_snapshots(data_dir):
    valid = _valid_trading_days()

    path = bhf.build_parquet(
        "nifty500",
        valid,
        20,
        start_date="2020-01-01",
        end_date=pd.Timestamp("2021-03-31"),
    )

    assert path == data_dir / "historical_nifty500.parquet"
    df = pd.read_parquet(path)
    assert df.index.name == "date"
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.is_monotonic_increasing
    assert len(df) == 5
    assert list(df.iloc[0]["tickers"]) == []
    assert list(df.loc[pd.Timestamp("2020-04-01"), "tickers"]) == ["AAA.NS"]
    assert list(df.iloc[-1]["tickers"]) == ["AAA.NS", "BBB.NS"]


def test_build_parquet_requires_end_date_and_handles_empty_history(data_dir):
    valid = _valid_trading_days()
    with pytest.raises(ValueError, match="end_date is required"):
        bhf.build_parquet("nifty500", valid, 20)

    empty = pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
    end = pd.Timestamp("2024-06-28")
    path = bhf.build_parquet("nse_total", empty, 20, end_date=end)

    df = pd.read_parquet(path)
    assert list(df.index) == [end]
    assert list(df.iloc[0]["tickers"]) == []


def test_build_csv_from_symbols_writes_gated_rows_and_empty_marker(data_dir):
    valid = _valid_trading_days()

    path = bhf.build_csv_from_symbols(
        "nifty500",
        valid,
        20,
        start_date="2020-01-01",
        end_date=pd.Timestamp("2021-03-31"),
    )

    assert path == data_dir / "historical_nifty500.csv"
    csv = pd.read_csv(path, dtype=str)
    assert list(csv.columns) == ["date", "ticker"]
    jan = csv[csv["date"] == "2020-01-01"]
    assert len(jan) == 1
    assert pd.isna(jan.iloc[0]["ticker"])
    apr = csv[csv["date"] == "2020-04-01"]
    assert apr["ticker"].tolist() == ["AAA.NS"]
    assert set(csv["ticker"].dropna()) == {"AAA.NS", "BBB.NS"}
    bbb_dates = csv[csv["ticker"] == "BBB.NS"]["date"]
    assert bbb_dates.min() == "2020-07-01"


def test_build_csv_from_symbols_requires_end_date_and_writes_fallback_marker(
    data_dir,
):
    with pytest.raises(ValueError, match="end_date is required"):
        bhf.build_csv_from_symbols("nifty500", _valid_trading_days(), 20)

    empty = pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
    end = pd.Timestamp("2024-06-28")
    path = bhf.build_csv_from_symbols("nse_total", empty, 20, end_date=end)

    csv = pd.read_csv(path, dtype=str)
    assert csv["date"].tolist() == ["2024-06-28"]
    assert pd.isna(csv.iloc[0]["ticker"])


def test_build_adnv_ranked_snapshots_ranks_recent_notional_volume():
    dates = pd.date_range("2020-01-01", periods=80, freq="B")
    strong = pd.DataFrame(
        {"Close": [100.0] * 80, "Volume": [1000.0] * 80}, index=dates
    )
    weak = pd.DataFrame(
        {"Close": [10.0] * 80, "Volume": [100.0] * 80}, index=dates
    )
    sparse = pd.DataFrame(
        {"Close": [100.0] * 10, "Volume": [1000.0] * 10}, index=dates[:10]
    )
    no_volume = pd.DataFrame({"Close": [100.0] * 80}, index=dates)
    tz_aware = strong.copy()
    tz_aware.index = tz_aware.index.tz_localize("Asia/Kolkata")
    market = {
        "STRONG.NS": strong,
        "WEAK.NS": weak,
        "SPARSE.NS": sparse,
        "NOVOL.NS": no_volume,
        "TZ.NS": tz_aware,
        "NONE.NS": None,
        "EMPTY.NS": pd.DataFrame(),
    }

    out = bhf._build_adnv_ranked_snapshots(
        market,
        start_date="2020-01-01",
        top_n=2,
        lookback_days=20,
        min_trading_days=15,
        end_date=pd.Timestamp("2020-07-01"),
    )

    assert out.index.name == "date"
    assert len(out) == 3
    assert list(out.iloc[0]["tickers"]) == []
    assert set(out.iloc[1]["tickers"]) == {"STRONG.NS", "TZ.NS"}
    assert set(out.iloc[2]["tickers"]) == {"STRONG.NS", "TZ.NS"}
    with pytest.raises(ValueError, match="end_date is required"):
        bhf._build_adnv_ranked_snapshots(market, "2020-01-01", end_date=None)


def test_write_snapshot_outputs_writes_parquet_and_csv(data_dir):
    idx = pd.DatetimeIndex(
        [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-04-01")], name="date"
    )
    snapshot = pd.DataFrame({"tickers": [["AAA.NS"], []]}, index=idx)

    path = bhf._write_snapshot_outputs("nifty500", snapshot)

    assert path == data_dir / "historical_nifty500.parquet"
    df = pd.read_parquet(path)
    assert list(df.index) == list(idx)
    assert list(df.iloc[0]["tickers"]) == ["AAA.NS"]
    assert list(df.iloc[1]["tickers"]) == []
    csv = pd.read_csv(data_dir / "historical_nifty500.csv", dtype=str)
    assert csv["date"].tolist() == ["2020-01-01", "2020-04-01"]
    assert csv.iloc[0]["ticker"] == "AAA.NS"
    assert pd.isna(csv.iloc[1]["ticker"])


# ─── Main orchestration ─────────────────────────────────────────────────────


def _market_frame(dates=("2020-01-02", "2020-01-03")):
    idx = pd.DatetimeIndex([pd.Timestamp(d) for d in dates])
    return pd.DataFrame(
        {"Close": [100.0] * len(idx), "Volume": [1000.0] * len(idx)}, index=idx
    )


def _write_baseline_parquet(data_dir, universe_type, dates, tickers_by_date):
    idx = pd.DatetimeIndex(
        [pd.Timestamp(d) for d in dates], name="date"
    )
    out = pd.DataFrame(
        {"tickers": [tickers_by_date[d] for d in dates]}, index=idx
    )
    path = data_dir / f"historical_{universe_type}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path)
    return path


def test_parse_args_reads_flags_from_sys_argv(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["build_historical_fallback.py", "--universe", "nse_total",
         "--start", "2019-06-01"],
    )
    args = bhf._parse_args()
    assert args.universe == "nse_total"
    assert args.start == "2019-06-01"

    defaults = bhf._parse_args([])
    assert defaults.universe == "both"
    assert defaults.start == "2015-01-01"


def test_run_nifty500_hybrid_merges_wayback_with_volume_gate(
    data_dir, monkeypatch
):
    config_calls = []
    fetch_calls = []
    current_symbols = ["AAA.NS", "BBB.NS"]
    existing_dates = ["2019-01-01", "2020-01-01", "2021-01-01", "2023-01-01"]
    existing_tickers = {
        "2019-01-01": ["VG.NS"],
        "2020-01-01": ["VG2.NS"],
        "2021-01-01": ["VG3.NS"],
        "2023-01-01": ["VG4.NS"],
    }
    snapshots = [
        ("2020-01-01", ["WB1.NS", "WB2.NS"]),
        ("2021-07-01", ["WB3.NS"]),
    ]

    monkeypatch.setattr(
        bhf, "_configure_runtime", lambda: config_calls.append("configured")
    )
    monkeypatch.setattr(
        bhf, "UltimateConfig",
        lambda: SimpleNamespace(HISTORY_GATE=5, IPO_DATES={}),
    )
    monkeypatch.setattr(
        bhf, "fetch_nifty500_wayback",
        lambda start_year=2015: (fetch_calls.append(start_year) or (snapshots, True)),
    )
    monkeypatch.setattr(
        bhf, "fetch_nifty500_current", lambda: list(current_symbols)
    )
    monkeypatch.setattr(
        bhf, "load_or_fetch",
        lambda syms, start, end, cfg=None: {
            "AAA.NS": _market_frame(),
            "BBB.NS": None,
            "CCC.NS": pd.DataFrame(),
            "DDD.NS": pd.DataFrame({"Close": [1.0, 2.0]}),
        },
    )
    build_calls = []

    def fake_build_parquet(
        universe_type, valid_trading_days, history_gate,
        start_date="2015-01-01", snap_freq="QS", end_date=None,
    ):
        build_calls.append(
            (universe_type, list(valid_trading_days.columns),
             history_gate, start_date, end_date)
        )
        assert (valid_trading_days["AAA.NS"] > 0).any()
        return _write_baseline_parquet(
            data_dir, universe_type, existing_dates, existing_tickers
        )

    csv_calls = []
    monkeypatch.setattr(bhf, "build_parquet", fake_build_parquet)
    monkeypatch.setattr(
        bhf, "build_csv_from_symbols",
        lambda universe_type, valid, gate, start_date="2015-01-01",
        snap_freq="QS", end_date=None: csv_calls.append(
            (universe_type, gate, start_date, end_date)
        ) or data_dir / "historical_nifty500.csv",
    )
    bhf.run(universe_arg="nifty500", start_date="2019-01-01")

    assert config_calls == ["configured"]
    assert fetch_calls == [2015]
    assert len(build_calls) == 1
    universe_type, columns, gate, start_date, end_date = build_calls[0]
    assert universe_type == "nifty500"
    assert columns == ["AAA.NS"]
    assert gate == 5
    assert start_date == "2019-01-01"
    assert isinstance(end_date, pd.Timestamp)
    assert end_date == end_date.normalize()
    assert len(csv_calls) == 1
    assert csv_calls[0][0] == "nifty500"

    merged = pd.read_parquet(data_dir / "historical_nifty500.parquet")
    assert list(merged.index) == [
        pd.Timestamp("2019-01-01"),
        pd.Timestamp("2020-01-01"),
        pd.Timestamp("2021-07-01"),
        pd.Timestamp("2023-01-01"),
    ]
    assert list(merged.loc[pd.Timestamp("2019-01-01"), "tickers"]) == ["VG.NS"]
    assert list(merged.loc[pd.Timestamp("2020-01-01"), "tickers"]) == [
        "WB1.NS",
        "WB2.NS",
    ]
    assert list(merged.loc[pd.Timestamp("2021-07-01"), "tickers"]) == ["WB3.NS"]
    assert list(merged.loc[pd.Timestamp("2023-01-01"), "tickers"]) == ["VG4.NS"]

    merged_csv = pd.read_csv(data_dir / "historical_nifty500.csv", dtype=str)
    assert set(merged_csv["ticker"]) == {
        "VG.NS", "WB1.NS", "WB2.NS", "WB3.NS", "VG4.NS",
    }
    assert set(merged_csv["date"]) == {
        "2019-01-01", "2020-01-01", "2021-07-01", "2023-01-01",
    }


def test_run_nifty500_without_wayback_falls_back_to_adnv(
    data_dir, monkeypatch, capsys
):
    load_calls = []
    adnv_calls = []

    monkeypatch.setattr(bhf, "_configure_runtime", lambda: None)
    monkeypatch.setattr(
        bhf, "UltimateConfig",
        lambda: SimpleNamespace(HISTORY_GATE=5, IPO_DATES={}),
    )
    monkeypatch.setattr(
        bhf, "fetch_nifty500_wayback", lambda start_year=2015: ([], False)
    )
    monkeypatch.setattr(bhf, "fetch_nifty500_current", lambda: [])
    monkeypatch.setattr(
        bhf, "load_or_fetch",
        lambda syms, start, end, cfg=None: (
            load_calls.append((list(syms), start, end)) or {"RELIANCE.NS": _market_frame()}
        ),
    )

    def fake_build_parquet(
        universe_type, valid_trading_days, history_gate,
        start_date="2015-01-01", snap_freq="QS", end_date=None,
    ):
        return _write_baseline_parquet(
            data_dir, universe_type, ["2021-01-01"], {"2021-01-01": ["CORE.NS"]}
        )

    monkeypatch.setattr(bhf, "build_parquet", fake_build_parquet)
    monkeypatch.setattr(
        bhf, "build_csv_from_symbols",
        lambda *a, **k: data_dir / "historical_nifty500.csv",
    )
    adnv_df = pd.DataFrame(
        {"tickers": [["RELIANCE.NS"]]},
        index=pd.DatetimeIndex([pd.Timestamp("2021-01-01")], name="date"),
    )

    def fake_adnv(**kwargs):
        adnv_calls.append(kwargs)
        return adnv_df

    monkeypatch.setattr(bhf, "_build_adnv_ranked_snapshots", fake_adnv)

    bhf.run(universe_arg="nifty500", start_date="2020-01-01")

    assert len(load_calls) == 1
    assert len(load_calls[0][0]) == len(bhf.NIFTY50_CORE)
    assert all(s.endswith(".NS") for s in load_calls[0][0])
    assert len(adnv_calls) == 1
    assert adnv_calls[0]["top_n"] == 500
    assert adnv_calls[0]["start_date"] == "2020-01-01"
    written = pd.read_parquet(data_dir / "historical_nifty500.parquet")
    assert list(written.loc[pd.Timestamp("2021-01-01"), "tickers"]) == [
        "RELIANCE.NS"
    ]
    assert (data_dir / "historical_nifty500.csv").exists()
    out = capsys.readouterr().out
    assert "BUILD COMPLETE" in out


def test_run_nifty500_keeps_volume_gate_when_adnv_empty(
    data_dir, monkeypatch
):
    monkeypatch.setattr(bhf, "_configure_runtime", lambda: None)
    monkeypatch.setattr(
        bhf, "UltimateConfig",
        lambda: SimpleNamespace(HISTORY_GATE=5, IPO_DATES={}),
    )
    monkeypatch.setattr(
        bhf, "fetch_nifty500_wayback", lambda start_year=2015: ([], False)
    )
    monkeypatch.setattr(bhf, "fetch_nifty500_current", lambda: ["AAA.NS"])
    monkeypatch.setattr(
        bhf, "load_or_fetch",
        lambda syms, start, end, cfg=None: {"AAA.NS": _market_frame()},
    )
    monkeypatch.setattr(
        bhf, "build_parquet",
        lambda universe_type, valid_trading_days, history_gate,
        start_date="2015-01-01", snap_freq="QS", end_date=None: (
            _write_baseline_parquet(
                data_dir, universe_type, ["2021-01-01"],
                {"2021-01-01": ["KEEP.NS"]},
            )
        ),
    )
    monkeypatch.setattr(
        bhf, "build_csv_from_symbols",
        lambda *a, **k: data_dir / "historical_nifty500.csv",
    )
    empty_adnv = pd.DataFrame(
        {"tickers": [[]]},
        index=pd.DatetimeIndex([pd.Timestamp("2021-01-01")], name="date"),
    )
    monkeypatch.setattr(
        bhf, "_build_adnv_ranked_snapshots", lambda **kwargs: empty_adnv
    )

    bhf.run(universe_arg="nifty500")

    written = pd.read_parquet(data_dir / "historical_nifty500.parquet")
    assert list(written.loc[pd.Timestamp("2021-01-01"), "tickers"]) == [
        "KEEP.NS"
    ]


def test_run_nse_total_builds_volume_gate_from_current_list(
    data_dir, monkeypatch
):
    load_calls = []
    build_calls = []
    csv_calls = []

    monkeypatch.setattr(bhf, "_configure_runtime", lambda: None)
    monkeypatch.setattr(
        bhf, "UltimateConfig",
        lambda: SimpleNamespace(HISTORY_GATE=7, IPO_DATES={}),
    )
    monkeypatch.setattr(
        bhf, "fetch_nse_total_current", lambda: ["AAA.NS", "BBB.NS"]
    )

    def fake_load_or_fetch(syms, start, end, cfg=None):
        load_calls.append((list(syms), start, end))
        return {"AAA.NS": _market_frame(), "BBB.NS": None}

    monkeypatch.setattr(bhf, "load_or_fetch", fake_load_or_fetch)

    def fake_build_parquet(
        universe_type, valid_trading_days, history_gate,
        start_date="2015-01-01", snap_freq="QS", end_date=None,
    ):
        build_calls.append(
            (universe_type, list(valid_trading_days.columns), history_gate,
             start_date, end_date)
        )
        return _write_baseline_parquet(
            data_dir, universe_type, ["2021-01-01"], {"2021-01-01": ["AAA.NS"]}
        )

    monkeypatch.setattr(bhf, "build_parquet", fake_build_parquet)
    monkeypatch.setattr(
        bhf, "build_csv_from_symbols",
        lambda universe_type, valid, gate, start_date="2015-01-01",
        snap_freq="QS", end_date=None: csv_calls.append(
            (universe_type, gate, start_date, end_date)
        ) or data_dir / f"historical_{universe_type}.csv",
    )
    monkeypatch.setattr(bhf, "fetch_nifty500_wayback", lambda **k: ([], False))
    monkeypatch.setattr(bhf, "fetch_nifty500_current", lambda: [])

    bhf.run(universe_arg="nse_total", start_date="2018-01-01")

    assert len(load_calls) == 1
    assert load_calls[0][0] == ["AAA.NS", "BBB.NS"]
    assert load_calls[0][1] == "2018-01-01"
    assert len(build_calls) == 1
    assert build_calls[0][0] == "nse_total"
    assert build_calls[0][1] == ["AAA.NS"]
    assert build_calls[0][2] == 7
    assert build_calls[0][3] == "2018-01-01"
    assert csv_calls[0][0] == "nse_total"
    assert csv_calls[0][1] == 7


def test_run_nse_total_falls_back_to_nifty50_floor_on_fetch_failure(
    data_dir, monkeypatch
):
    load_calls = []

    monkeypatch.setattr(bhf, "_configure_runtime", lambda: None)
    monkeypatch.setattr(
        bhf, "UltimateConfig",
        lambda: SimpleNamespace(HISTORY_GATE=5, IPO_DATES={}),
    )
    monkeypatch.setattr(bhf, "fetch_nse_total_current", lambda: [])
    monkeypatch.setattr(
        bhf, "load_or_fetch",
        lambda syms, start, end, cfg=None: (
            load_calls.append(list(syms)) or {"RELIANCE.NS": _market_frame()}
        ),
    )
    monkeypatch.setattr(
        bhf, "build_parquet",
        lambda universe_type, valid_trading_days, history_gate,
        start_date="2015-01-01", snap_freq="QS", end_date=None: (
            _write_baseline_parquet(
                data_dir, universe_type, ["2021-01-01"],
                {"2021-01-01": ["RELIANCE.NS"]},
            )
        ),
    )
    monkeypatch.setattr(
        bhf, "build_csv_from_symbols",
        lambda *a, **k: data_dir / "historical_nse_total.csv",
    )

    bhf.run(universe_arg="nse_total")

    assert len(load_calls) == 1
    assert load_calls[0] == [
        bhf.normalize_ns_ticker(s) for s in bhf.NIFTY50_CORE
    ]
    assert len(load_calls[0]) == 50


def test_run_default_both_universes(data_dir, monkeypatch):
    calls = []

    monkeypatch.setattr(bhf, "_configure_runtime", lambda: None)
    monkeypatch.setattr(
        bhf, "UltimateConfig",
        lambda: SimpleNamespace(HISTORY_GATE=5, IPO_DATES={}),
    )
    monkeypatch.setattr(
        bhf, "fetch_nifty500_wayback",
        lambda start_year=2015: (calls.append("wayback") or ([], False)),
    )
    monkeypatch.setattr(
        bhf, "fetch_nifty500_current",
        lambda: calls.append("nifty_current") or ["AAA.NS"],
    )
    monkeypatch.setattr(
        bhf, "fetch_nse_total_current",
        lambda: calls.append("nse_total_current") or ["AAA.NS"],
    )
    monkeypatch.setattr(
        bhf, "load_or_fetch",
        lambda syms, start, end, cfg=None: {"AAA.NS": _market_frame()},
    )
    monkeypatch.setattr(
        bhf, "build_parquet",
        lambda universe_type, valid_trading_days, history_gate,
        start_date="2015-01-01", snap_freq="QS", end_date=None: (
            calls.append(f"build_parquet:{universe_type}") or
            _write_baseline_parquet(
                data_dir, universe_type, ["2021-01-01"],
                {"2021-01-01": ["AAA.NS"]},
            )
        ),
    )
    monkeypatch.setattr(
        bhf, "build_csv_from_symbols",
        lambda universe_type, *a, **k: (
            calls.append(f"build_csv:{universe_type}") or
            data_dir / f"historical_{universe_type}.csv"
        ),
    )
    empty_adnv = pd.DataFrame(
        {"tickers": [[]]},
        index=pd.DatetimeIndex([pd.Timestamp("2021-01-01")], name="date"),
    )
    monkeypatch.setattr(
        bhf, "_build_adnv_ranked_snapshots", lambda **kwargs: empty_adnv
    )

    bhf.run()

    assert "wayback" in calls
    assert "nifty_current" in calls
    assert "nse_total_current" in calls
    assert "build_parquet:nifty500" in calls
    assert "build_parquet:nse_total" in calls
    assert "build_csv:nifty500" in calls
    assert "build_csv:nse_total" in calls
