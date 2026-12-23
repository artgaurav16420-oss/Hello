"""
historical_builder.py
=====================
Build point-in-time (PIT) universe files for survivorship-safe backtests from
local raw archive data.

Primary data source:
    data/raw_nifty_archives.csv, produced by build_historical_fallback.py
    (Wayback Machine snapshots of the official NSE Nifty 500 constituent CSV
    plus volume-gated fallbacks). Supported archive layouts:
        Format A: long rows: date,ticker
        Format B: wide rows by ticker: ticker,YYYY-MM-DD,...
        Format C: wide rows by date: date,TICKER_A,TICKER_B,...

Pipeline:
    1. build_historical_csv() normalizes the archive into a (date, ticker) CSV.
    2. build_parquet_from_csv() converts that CSV into the PIT parquet consumed
       by universe_manager.get_historical_universe() (one row per snapshot date
       with a "tickers" list column).

If data/raw_nifty_archives.csv is absent, main() delegates to
build_historical_fallback.run() to generate it. nse_total is not built from
this archive: no public historical constituent archive exists for the full NSE
Total universe.
"""

from __future__ import annotations

import osqp_preimport  # noqa: F401 # MUST be first to prevent Windows Access Violation
import logging
from pathlib import Path

import pandas as pd
import requests

from shared_utils import (
    normalize_ns_ticker,
)

logger = logging.getLogger(__name__)

DATA_DIR = Path("data")

# Default historical NIFTY500 parquet filename used by bootstrap_historical_parquet().
NIFTY500_PARQUET_FILENAME = "historical_nifty500.parquet"

# Remote master archives used by main() bootstrapping flow.
REMOTE_ARCHIVE_URLS: dict[str, list[str]] = {
    "nifty500": [],
    "nse_total": [],
}

# ── Constants ─────────────────────────────────────────────────────────────────

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}


def build_parquet_from_csv(csv_path: str, output_path: str) -> Path:
    """
    Convert a PIT CSV (date, ticker) into the parquet format expected by
    universe_manager.get_historical_universe().

    Required parquet schema:
        Index : DatetimeIndex named "date" — one row per recorded snapshot date.
        Column: "tickers" — Python list of .NS-suffixed ticker strings.
    """
    csv = Path(csv_path)
    if not csv.exists():
        raise FileNotFoundError(
            f"[HistoricalBuilder] CSV source not found: {csv_path}. "
            "Run build_historical_csv() first."
        )

    df = pd.read_csv(csv)
    if df.empty or "date" not in df.columns or "ticker" not in df.columns:
        raise ValueError(
            f"[HistoricalBuilder] CSV at {csv_path} is empty or missing required columns."
        )
    # Parse the date column explicitly with pd.to_datetime so malformed values
    # are coerced to NaT and dropped below.
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df[df["date"].notna()].copy()

    # Normalise tickers
    df["ticker"] = df["ticker"].astype(str).str.strip().apply(normalize_ns_ticker)
    df = df[df["ticker"].str.endswith(".NS")]

    # Group by snapshot date → sorted unique ticker list
    rows = (
        df.groupby(df["date"].dt.normalize())["ticker"]
        .agg(lambda x: sorted(x.unique().tolist()))
    )
    out_df = pd.DataFrame({"tickers": rows})
    out_df.index = pd.DatetimeIndex(out_df.index, name="date")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        out_df.to_parquet(path, engine="pyarrow")
    except Exception:
        out_df.to_parquet(path)
    logger.info(
        "[HistoricalBuilder] Wrote %d PIT snapshots → %s",
        len(out_df),
        path,
    )
    return path


def bootstrap_historical_parquet(
    output_path: str = str(DATA_DIR / NIFTY500_PARQUET_FILENAME),
    default_tickers: list[str] | None = None,
) -> Path:
    """
    Last-resort stub parquet.  Attempts to derive content from the sibling CSV
    (same stem, .csv extension) before falling back to a minimal stub.

    WARNING: The stub path (3 tickers, today's date only) causes every
    historical backtest lookup to miss because universe_manager checks
    `available_dates <= rebalance_date` — a single row dated today will
    never match any historical date.  Always prefer build_parquet_from_csv().
    """
    path = Path(output_path)

    sibling_csv = path.with_suffix(".csv")
    if sibling_csv.exists():
        logger.info(
            "[HistoricalBuilder] Found sibling CSV %s — building parquet from it.",
            sibling_csv,
        )
        return build_parquet_from_csv(str(sibling_csv), output_path)

    tickers = default_tickers or ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS"]
    logger.warning(
        "[HistoricalBuilder] Bootstrapping %s with a 3-ticker stub universe. "
        "This parquet has a single row dated today and will cause every historical "
        "universe lookup to miss — run main() to produce a proper PIT parquet.",
        output_path,
    )
    idx = pd.DatetimeIndex([pd.Timestamp.today().normalize()], name="date")
    df = pd.DataFrame({"tickers": [tickers]}, index=idx)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Pin engine="pyarrow" so list-valued tickers cells round-trip correctly.
    # universe_manager._load_historical_universe_df also pins pyarrow, so both
    # ends of the parquet channel use the same engine.
    try:
        df.to_parquet(path, engine="pyarrow")
    except Exception:
        df.to_parquet(path)
    return path


# ─────────────────────────────────────────────────────────────────────────────
# PARQUET VERIFICATION
# ─────────────────────────────────────────────────────────────────────────────

def _to_list(val) -> list:
    """Coerce parquet-loaded tickers (list or numpy array) to a Python list."""
    import numpy as np
    if isinstance(val, (list, np.ndarray)):
        return list(val)
    if hasattr(val, "tolist"):
        out = val.tolist()
        return out if isinstance(out, list) else [out]
    return [val] if val else []


def _flatten_tickers_cell(val) -> list:
    """Flatten a parquet tickers cell, handling duplicate-index Series rows."""
    if isinstance(val, pd.Series):
        flattened: list = []
        for item in val.tolist():
            flattened.extend(_to_list(item))
        return flattened
    return _to_list(val)

def verify_parquet(parquet_path: str) -> bool:
    """
    Print a diagnostic summary of the parquet file and return True if it
    looks like a valid PIT universe.

    Run this after building to confirm the data is correct before optimizing.
    """
    path = Path(parquet_path)
    if not path.exists():
        print(f"[Verify] MISSING: {parquet_path}")
        return False

    try:
        df = pd.read_parquet(path, engine="pyarrow")
    except Exception:
        df = pd.read_parquet(path)
    dates = df.index.unique().sort_values()
    n_dates = len(dates)

    print(f"\n{'='*60}")
    print(f"Parquet: {parquet_path}")
    print(f"{'='*60}")
    print(f"  Snapshot dates  : {n_dates}")

    if n_dates == 0:
        print("  STATUS: EMPTY — rebuild required")
        return False

    print(f"  Date range      : {dates[0].date()} → {dates[-1].date()}")

    # Sample sizes
    sample_dates = [d for d in dates if pd.Timestamp("2019-01-01") <= d <= pd.Timestamp("2022-12-31")]
    if sample_dates:
        sizes = []
        for d in sample_dates[:8]:
            row = df.loc[d, "tickers"]
            n = len(_flatten_tickers_cell(row))
            sizes.append((d.date(), n))
        print("  Sample sizes (2019-2022):")
        for d, n in sizes:
            flag = " ← BIASED (today's list?)" if n > 510 else ""
            print(f"    {d}: {n} members{flag}")

    # Sanity checks
    issues = []

    if n_dates < 20:
        issues.append(f"Too few snapshots ({n_dates}), expected 20+")

    if dates[-1] < pd.Timestamp.today() - pd.Timedelta(days=365):
        issues.append(f"Latest snapshot is >1 year old ({dates[-1].date()})")

    # Check if all dates return the same members (sign of current-list backfill)
    if n_dates >= 3:
        first_members = set(_to_list(df.iloc[0]["tickers"]))
        last_members  = set(_to_list(df.iloc[-1]["tickers"]))
        if first_members and last_members:
            overlap = len(first_members & last_members)
            divergence_pct = 100 * (1 - overlap / max(len(first_members), len(last_members), 1))
            print(f"  First vs Last overlap: {overlap} common, "
                  f"{divergence_pct:.1f}% divergence")
            if divergence_pct < 1.0 and n_dates > 5:
                issues.append(
                    "First and last snapshot are nearly identical "
                    "(classic sign of current-list back-fill, i.e. survivorship bias)"
                )

    # Check pre-2021 snapshots for known late-joiners
    late_joiners = {"ZOMATO.NS", "NYKAA.NS", "PAYTM.NS", "POLICYBAZAAR.NS", "IREDA.NS"}
    pre_2021_dates = [d for d in dates if d < pd.Timestamp("2021-07-01")]
    found_late_all: set[str] = set()
    for pre_date in pre_2021_dates:
        pre_members = set(_flatten_tickers_cell(df.loc[pre_date, "tickers"]))
        found_late = late_joiners & pre_members
        if found_late:
            found_late_all.update(found_late)
    
    if found_late_all:
        issues.append(
            f"Pre-2021 snapshot contains post-2021 IPOs: {found_late_all} "
            "(CONFIRMS survivorship bias — these stocks didn't exist then)"
        )

    if issues:
        print("\n  ⚠ ISSUES FOUND:")
        for issue in issues:
            print(f"    • {issue}")
        print("\n  STATUS: BIASED / INVALID — rebuild required")
        return False
    print("\n  STATUS: OK — looks like valid PIT data")
    return True


# ─────────────────────────────────────────────────────────────────────────────
# BUILD HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def build_historical_csv(universe_type: str, output_path: str) -> Path:
    """
    Build a PIT (date, ticker) CSV for `universe_type` from the local raw
    archive data/raw_nifty_archives.csv produced by build_historical_fallback.py.

    Parameters
    ----------
    universe_type : "nifty500" (only supported value; nse_total skipped)
    output_path   : path to write the CSV
    """
    if universe_type.lower() == "nse_total":
        raise NotImplementedError(
            "[HistoricalBuilder] nse_total PIT data is not available from the "
            "Wayback Machine source. Use 'nifty500' universe for survivorship-safe "
            "backtesting. NSE Total contains thousands of tickers and no public "
            "historical constituent archive exists."
        )

    if universe_type.lower() != "nifty500":
        raise ValueError(
            f"[HistoricalBuilder] Unsupported universe_type: {universe_type!r}. "
            "Only 'nifty500' is supported."
        )

    output = Path(output_path)

    # Deterministic/offline-first path used by tests and production pipelines:
    # consume the local master archive if available.
    local_master = DATA_DIR / "raw_nifty_archives.csv"
    if local_master.exists():
        df = _load_master_archive(universe_type)
        output.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output, index=False)
        logger.info("[HistoricalBuilder] Built %s from local raw archive %s", output, local_master)
        return output

    raise FileNotFoundError(
        "[HistoricalBuilder] Raw archive missing: data/raw_nifty_archives.csv. "
        "Run build_historical_fallback.py first (or historical_builder.main())."
    )

def _load_master_archive(universe_type: str) -> pd.DataFrame:
    """Load and normalize raw archive CSV into canonical (date,ticker) rows."""
    if universe_type.lower() != "nifty500":
        raise ValueError("[HistoricalBuilder] _load_master_archive currently supports only 'nifty500'.")

    raw = DATA_DIR / "raw_nifty_archives.csv"
    if not raw.exists():
        raise FileNotFoundError(f"[HistoricalBuilder] Raw archive missing: {raw}")

    df = pd.read_csv(raw)
    cols = [str(c).strip() for c in df.columns]
    norm = [c.lower() for c in cols]

    # Format A: long rows -> date,ticker
    if "date" in norm and "ticker" in norm:
        dcol = cols[norm.index("date")]
        tcol = cols[norm.index("ticker")]
        out = df[[dcol, tcol]].rename(columns={dcol: "date", tcol: "ticker"})
    # Format B: wide rows by ticker -> ticker,YYYY-MM-DD,...
    elif "ticker" in norm:
        tcol = cols[norm.index("ticker")]
        value_cols = [c for c in cols if c != tcol]
        melted = df.melt(id_vars=[tcol], value_vars=value_cols, var_name="date", value_name="included")
        # pd.to_numeric(errors="coerce") converts any non-numeric cell (e.g.
        # empty string, "N/A") to NaN; fillna(0) then maps NaN → 0; "> 0"
        # rejects zeros, negatives, and the coerced NaN placeholders. Only
        # strictly positive numeric values count as "present", the correct
        # semantics for membership flags in all known formats.
        included = pd.to_numeric(melted["included"], errors="coerce").fillna(0) > 0
        out = melted.loc[included, ["date", tcol]].rename(columns={tcol: "ticker"})
    # Format C: wide rows by date -> date,TICKER_A,TICKER_B,...
    elif "date" in norm:
        dcol = cols[norm.index("date")]
        ticker_cols = [c for c in cols if c != dcol]
        melted = df.melt(id_vars=[dcol], value_vars=ticker_cols, var_name="ticker", value_name="included")
        # Same truthy filter as Format B — see comment above.
        included = pd.to_numeric(melted["included"], errors="coerce").fillna(0) > 0
        out = melted.loc[included, [dcol, "ticker"]].rename(columns={dcol: "date"})
    else:
        raise ValueError("[HistoricalBuilder] Unsupported archive format.")

    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    out = out[out["date"].notna()].copy()
    out["ticker"] = out["ticker"].astype(str).str.strip().map(normalize_ns_ticker)
    out = out[out["ticker"] != ""]
    out = out[["date", "ticker"]].drop_duplicates().sort_values(["date", "ticker"]).reset_index(drop=True)
    return out


def _download_archive(universe_type: str, output_path: Path) -> Path:
    """
    Download/verify a historical universe archive from a remote source.

    Args:
        universe_type (str): Key for the universe (e.g. 'nifty500').
        output_path (Path): Filesystem path to save the downloaded parquet.

    Returns:
        Path: The confirmed path to the downloaded archive.

    Raises:
        RuntimeError: If the remote download fails or the file is corrupt.
    """
    urls = REMOTE_ARCHIVE_URLS.get(universe_type, [])
    if not urls:
        raise FileNotFoundError(f"[HistoricalBuilder] No remote archive URL configured for {universe_type}. Build via build_historical_fallback.py instead.")

    for url in urls:
        try:
            resp = requests.get(url, headers=_HEADERS, timeout=20)
            resp.raise_for_status()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(resp.text, encoding="utf-8")
            return output_path
        except Exception as exc:
            logger.warning("[HistoricalBuilder] Archive download failed from %s: %s", url, exc)

    raise FileNotFoundError(f"[HistoricalBuilder] Failed to download archive for {universe_type}.")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """
    Build the full set of PIT universe files needed for survivorship-safe backtests.

    Steps:
        1. Build the nifty500 PIT CSV from data/raw_nifty_archives.csv via
           build_historical_csv(); if the archive is absent, delegate to
           build_historical_fallback.run() to generate it.
        2. Convert the CSV to parquet via build_parquet_from_csv().
        3. Verify the parquet for obvious bias (--verify).

    Note: nse_total is intentionally skipped unless an archive or remote URL is
    configured — no public historical constituent archive exists for the full
    NSE Total universe.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(message)s",
        datefmt="%H:%M:%S",
    )

    csv_path     = DATA_DIR / "historical_nifty500.csv"
    parquet_path = DATA_DIR / NIFTY500_PARQUET_FILENAME

    print("\n" + "=" * 60)
    print("  HISTORICAL BUILDER — PIT Universe Construction")
    print("=" * 60)

    for universe in ("nifty500", "nse_total"):
        if universe == "nse_total" and not (
            (DATA_DIR / "historical_nse_total.csv").exists()
            or (DATA_DIR / "raw_nse_total_archives.csv").exists()
            or REMOTE_ARCHIVE_URLS.get("nse_total")
        ):
            logger.info("[HistoricalBuilder] Skipping nse_total — no archive source available.")
            continue
        normalized_csv = DATA_DIR / f"historical_{universe}.csv"
        parquet_out = DATA_DIR / f"historical_{universe}.parquet"

        if normalized_csv.exists():
            build_parquet_from_csv(str(normalized_csv), str(parquet_out))
            continue

        if universe == "nifty500":
            # Prefer local master archives if they exist.
            try:
                build_historical_csv("nifty500", str(csv_path))
                build_parquet_from_csv(str(csv_path), str(parquet_path))
                continue
            except FileNotFoundError:
                pass

            # If user relies on the production fallback builder, invoke it directly.
            try:
                import build_historical_fallback as bhf
                bhf.run(universe_arg="nifty500", start_date="2015-01-01")
                if normalized_csv.exists():
                    build_parquet_from_csv(str(normalized_csv), str(parquet_out))
                    continue
            except Exception as exc:
                logger.warning("[HistoricalBuilder] build_historical_fallback run failed: %s", exc)

        # Optional remote bootstrap path (primarily for CI/tests where URLs are monkeypatched).
        raw_path = DATA_DIR / f"raw_{universe}_archives.csv"
        if not raw_path.exists():
            _download_archive(universe, raw_path)

        tmp = pd.read_csv(raw_path)
        if not {"date", "ticker"}.issubset({c.lower() for c in tmp.columns}):
            raise ValueError(f"[HistoricalBuilder] Unsupported archive schema for {raw_path}.")

        tmp.columns = [c.lower() for c in tmp.columns]
        tmp["ticker"] = tmp["ticker"].astype(str).map(normalize_ns_ticker)
        tmp = tmp[tmp["ticker"] != ""]
        tmp[["date", "ticker"]].to_csv(normalized_csv, index=False)
        build_parquet_from_csv(str(normalized_csv), str(parquet_out))


if __name__ == "__main__":
    import sys

    # Support --verify flag for quick inspection without rebuilding
    if "--verify" in sys.argv:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        parquet_path = DATA_DIR / NIFTY500_PARQUET_FILENAME
        is_valid = verify_parquet(str(parquet_path))
        sys.exit(0 if is_valid else 1)

    main()
