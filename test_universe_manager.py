import osqp_preimport  # noqa: F401 # MUST be first to prevent Windows Access Violation
import logging

import pandas as pd
import pytest
import universe_manager as um
from universe_manager import _apply_adv_filter


@pytest.fixture(autouse=True)
def reset_universe_warning_state():
    um._clear_all_caches()
    yield
    um._clear_all_caches()


def test_get_historical_universe_uses_csv_without_survivorship_warning(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "historical_nifty500.csv").write_text(
        "date,ticker\n2020-01-01,RELIANCE.NS\n2020-01-01,INFY.NS\n",
        encoding="utf-8",
    )

    caplog.set_level(logging.WARNING)
    members = um.get_historical_universe("nifty500", pd.Timestamp("2020-02-01"))

    assert members == ["INFY.NS", "RELIANCE.NS"]
    assert "survivorship bias" not in caplog.text.lower()


def test_get_historical_universe_warns_when_no_parquet_or_csv(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()

    caplog.set_level(logging.WARNING)
    members = um.get_historical_universe("nifty500", pd.Timestamp("2020-02-01"))

    assert members == []
    assert "survivorship bias risk" in caplog.text.lower()


def test_get_historical_universe_parquet_cache_reuses_dataframe(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    df = pd.DataFrame(
        {"tickers": [["AAA.NS", "BBB.NS"]]},
        index=pd.DatetimeIndex([pd.Timestamp("2020-01-01")]),
    )
    hist_file = data_dir / "historical_nifty500.parquet"
    df.to_parquet(hist_file)

    read_calls = {"n": 0}
    original = um.pd.read_parquet

    def _spy_read_parquet(path, *args, **kwargs):
        read_calls["n"] += 1
        return original(path, *args, **kwargs)

    monkeypatch.setattr(um.pd, "read_parquet", _spy_read_parquet)

    first = um.get_historical_universe("nifty500", pd.Timestamp("2020-01-15"))
    second = um.get_historical_universe("nifty500", pd.Timestamp("2020-01-20"))

    assert first == ["AAA.NS", "BBB.NS"]
    assert second == ["AAA.NS", "BBB.NS"]
    assert read_calls["n"] == 1


# ─── _apply_adv_filter .NS-suffix regression tests ───────────────────────────

def _make_adv_market_data(symbols):
    """
    Produce a minimal market_data dict keyed by .NS-suffixed symbols, each
    with enough Close/Volume rows to satisfy compute_single_adv's 20-period
    rolling window.
    """
    import numpy as np
    data = {}
    for sym in symbols:
        ns = sym if sym.endswith(".NS") else f"{sym}.NS"
        idx = pd.date_range("2024-01-01", periods=30, freq="B")
        data[ns] = pd.DataFrame(
            {"Close": np.ones(30) * 500.0, "Volume": np.ones(30) * 1e6},
            index=idx,
        )
    return data


def test_apply_adv_filter_returns_ns_suffixed_from_bare_input(monkeypatch):
    """
    Regression test: _apply_adv_filter must return .NS-suffixed ticker strings
    even when the input list contains bare symbols (e.g. "RELIANCE" not
    "RELIANCE.NS").

    """
    import data_cache
    from momentum_engine import UltimateConfig

    bare_inputs = ["RELIANCE", "TCS", "INFY"]

    def _fake_load_or_fetch(tickers, start, end, cfg=None):
        return _make_adv_market_data(tickers)

    monkeypatch.setattr(data_cache, "load_or_fetch", _fake_load_or_fetch)

    result = _apply_adv_filter(bare_inputs, UltimateConfig(MIN_ADV_CRORES=1))

    assert all(t.endswith(".NS") for t in result), (
        f"_apply_adv_filter returned bare symbols: "
        f"{[t for t in result if not t.endswith('.NS')]}"
    )


def test_apply_adv_filter_returns_ns_suffixed_from_already_suffixed_input(monkeypatch):
    """
    Idempotency: inputs already carrying .NS suffix must not be double-suffixed
    ("RELIANCE.NS.NS") and must still appear in output as "RELIANCE.NS".
    """
    ns_inputs = ["RELIANCE.NS", "TCS.NS"]

    import data_cache

    def _fake_load_or_fetch(tickers, start, end, cfg=None):
        return _make_adv_market_data(tickers)

    monkeypatch.setattr(data_cache, "load_or_fetch", _fake_load_or_fetch)

    from momentum_engine import UltimateConfig
    cfg = UltimateConfig(MIN_ADV_CRORES=1)  # tiny threshold — all pass

    result = _apply_adv_filter(ns_inputs, cfg)

    assert all(t.endswith(".NS") for t in result), (
        f"Suffixed input produced non-.NS output: {result}"
    )
    assert not any(t.endswith(".NS.NS") for t in result), (
        f"Double-suffix detected: {[t for t in result if t.endswith('.NS.NS')]}"
    )


def test_apply_adv_filter_excludes_below_adv_threshold(monkeypatch):
    """
    Tickers with ADV below the configured minimum must be absent from the result,
    regardless of suffix form.
    """
    import numpy as np
    import data_cache

    tickers = ["LIQUID", "ILLIQUID"]

    def _fake_load_or_fetch(chunk, start, end, cfg=None):
        # LIQUID.NS has 500 × 1e6 = ₹50Cr daily notional (passes ₹10Cr floor).
        # ILLIQUID.NS has 1 × 1 = ₹1 daily notional (fails).
        idx = pd.date_range("2024-01-01", periods=30, freq="B")
        return {
            "LIQUID.NS":   pd.DataFrame({"Close": np.ones(30) * 500.0,  "Volume": np.ones(30) * 1e6}, index=idx),
            "ILLIQUID.NS": pd.DataFrame({"Close": np.ones(30) * 1.0,    "Volume": np.ones(30) * 1.0},  index=idx),
        }

    monkeypatch.setattr(data_cache, "load_or_fetch", _fake_load_or_fetch)

    from momentum_engine import UltimateConfig
    cfg = UltimateConfig(MIN_ADV_CRORES=10)

    result = _apply_adv_filter(tickers, cfg)

    assert "LIQUID.NS" in result,   "LIQUID must pass the ADV filter."
    assert "ILLIQUID.NS" not in result, "ILLIQUID must be excluded by the ADV filter."


def test_apply_adv_filter_raises_on_any_chunk_failure(monkeypatch):
    """
    If any chunk fetch fails, _apply_adv_filter must raise UniverseFetchError
    rather than silently returning a partial filtered list.
    """
    import data_cache
    import numpy as np
    from momentum_engine import UltimateConfig

    tickers = [f"SYM{i:03d}" for i in range(76)]

    def _fake_load_or_fetch(chunk, start, end, cfg=None):
        if "SYM075" in chunk:
            raise RuntimeError("chunk boom")

        idx = pd.date_range("2024-01-01", periods=30, freq="B")
        return {
            f"{sym}.NS": pd.DataFrame(
                {"Close": np.ones(30) * 500.0, "Volume": np.ones(30) * 1e6},
                index=idx,
            )
            for sym in chunk
        }

    monkeypatch.setattr(data_cache, "load_or_fetch", _fake_load_or_fetch)

    with pytest.raises(um.UniverseFetchError, match="ADV filter failed for 1 chunk"):
        _apply_adv_filter(tickers, UltimateConfig(MIN_ADV_CRORES=1))


def test_get_sector_map_prefers_batched_yfinance_tickers(monkeypatch):
    calls = {"tickers": 0, "ticker": 0}

    class _Obj:
        def __init__(self, sector):
            self.info = {"sector": sector}

    class _Batch:
        def __init__(self):
            self.tickers = {"FOO.NS": _Obj("Energy"), "BAR.NS": _Obj("IT")}

    class _YF:
        @staticmethod
        def Tickers(_symbols):
            calls["tickers"] += 1
            return _Batch()

        @staticmethod
        def Ticker(_symbol):
            calls["ticker"] += 1
            return _Obj("Unknown")

    monkeypatch.setitem(__import__('sys').modules, 'yfinance', _YF)

    out = um.get_sector_map(["FOO.NS", "BAR.NS"], use_cache=False)

    assert out == {"FOO.NS": "Energy", "BAR.NS": "IT"}
    assert calls["tickers"] == 1
    assert calls["ticker"] == 0, "Fallback per-ticker path should not be called when batch succeeds"


def test_get_sector_map_falls_back_when_batch_tickers_raises_runtime_error(monkeypatch):
    class _YFDataException(Exception):
        pass

    class _Obj:
        def __init__(self, sector):
            self.info = {"sector": sector}

    class _YF:
        @staticmethod
        def Tickers(_symbols):
            raise _YFDataException("Yahoo API requires curl_cffi session")

        @staticmethod
        def Ticker(_symbol, session=None):
            return _Obj("Unknown")

    monkeypatch.setitem(__import__("sys").modules, "yfinance", _YF)

    out = um.get_sector_map(["FOO.NS"], use_cache=False)

    assert out == {"FOO.NS": "Unknown"}


def test_sector_timeout_session_enforces_configured_timeout(monkeypatch):
    captured = {}

    def _fake_request(self, method, url, **kwargs):
        captured["method"] = method
        captured["url"] = url
        captured["timeout"] = kwargs.get("timeout")
        return object()

    monkeypatch.setattr(um.requests.Session, "request", _fake_request)

    with um._SectorTimeoutSession(12.5) as session:
        session.request("GET", "https://example.com", timeout=99)

    assert captured == {
        "method": "GET",
        "url": "https://example.com",
        "timeout": 12.5,
    }


def test_get_sector_map_threaded_fallback_uses_configured_timeout(monkeypatch):
    captured = {}

    class _Obj:
        def __init__(self):
            self.info = {"sector": "Energy"}

    class _YF:
        @staticmethod
        def Tickers(*_args, **_kwargs):
            raise RuntimeError("batch down")

        @staticmethod
        def Ticker(symbol, session=None):
            captured["symbol"] = symbol
            captured["is_timeout_session"] = isinstance(
                session, um._SectorTimeoutSession
            )
            captured["timeout"] = getattr(session, "_sector_timeout", None)
            return _Obj()

    class _Cfg:
        SECTOR_FETCH_TIMEOUT = 17.5

    monkeypatch.setitem(__import__("sys").modules, "yfinance", _YF)

    out = um.get_sector_map(["FOO.NS"], use_cache=False, cfg=_Cfg())

    assert out == {"FOO.NS": "Energy"}
    assert captured == {
        "symbol": "FOO.NS",
        "is_timeout_session": True,
        "timeout": 17.5,
    }

def test_apply_adv_filter_deduplicates_ns_equivalents(monkeypatch):
    import data_cache
    from momentum_engine import UltimateConfig

    inputs = ["RELIANCE", "RELIANCE.NS", "TCS"]

    def _fake_load_or_fetch(tickers, start, end, cfg=None):
        return _make_adv_market_data(tickers)

    monkeypatch.setattr(data_cache, "load_or_fetch", _fake_load_or_fetch)

    out = _apply_adv_filter(inputs, UltimateConfig(MIN_ADV_CRORES=1))

    assert out.count("RELIANCE.NS") == 1


def test_apply_adv_filter_with_explicit_cfg_does_not_import_momentum_engine():
    import os
    import subprocess
    import sys
    import textwrap
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent
    code = textwrap.dedent(
        """
        import osqp_preimport  # noqa: F401
        import sys
        import numpy as np
        import pandas as pd
        import data_cache
        import universe_manager as um

        idx = pd.date_range("2024-01-01", periods=30, freq="B")
        frame = pd.DataFrame(
            {"Close": np.full(30, 500.0), "Volume": np.full(30, 1e6)},
            index=idx,
        )

        class _Cfg:
            ADV_LOOKBACK = 20
            MIN_ADV_CRORES = 1

        data_cache.load_or_fetch = lambda *args, **kwargs: {"AAA.NS": frame}
        out = um._apply_adv_filter(["AAA.NS"], _Cfg())
        assert out == ["AAA.NS"]
        assert "momentum_engine" not in sys.modules
        """
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
