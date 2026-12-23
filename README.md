![CodeRabbit Pull Request Reviews](https://img.shields.io/coderabbit/prs/github/artgaurav16420-oss/Hello?utm_source=oss&utm_medium=github&utm_campaign=artgaurav16420-oss%2FHello&labelColor=171717&color=FF570A&link=https%3A%2F%2Fcoderabbit.ai&label=CodeRabbit+Reviews)

# Ultimate Momentum

Ultimate Momentum is an automated Indian equity portfolio engine focused on NSE-listed stocks. It combines momentum-based security selection with portfolio construction controls designed for realistic execution workflows and daily operations.

The project includes both live/paper workflow orchestration and historical research tooling. Strategy evaluation emphasizes risk-aware behavior, including CVaR-oriented constraints and out-of-sample validation for robust parameter selection.

Current application version: v11.48 (`daily_workflow.py`). Bundled optimizer: v11.58 (`OBJECTIVE_VERSION = "fitness_v11_58"` in `optimizer.py`).

See `User Guide.txt` for the step-by-step operator guide covering installation, the optimizer workflow, the daily CLI menu, corporate actions, production notes, and troubleshooting.

## Prerequisites

- Python 3.11+ (tested on 3.11 and 3.13; required by dependencies such as `filelock` and for modern typing syntax such as `str | None`)
- System dependencies required by Python packages in `requirements-lock.txt` (for example, compiler/build tooling as needed by your platform)

## Installation

Direct runtime dependencies are pinned to exact versions in `requirements-lock.txt` (the same pinned direct dependencies as `requirements.txt`); transitive dependencies are not locked and may vary with pip's resolution:

```bash
pip install -r requirements-lock.txt
```

For development and tests (includes pytest, pytest-cov, flake8, and mypy):

```bash
pip install -r requirements-lock.txt -r requirements-dev.txt
```

## Configuration

- Create a `.env` file in the repository root for optional credentials and provider settings (loaded best-effort; already-set environment variables take precedence):
  - `GROWW_API_TOKEN=<your_token>` — when set, `GrowwProvider` is the primary market-data provider; otherwise `YFinanceProvider` is primary. YFinance remains in the provider chain as a fallback.
  - `FALLBACK_API_KEY=<key>` (optional secondary AlphaVantage provider) and `FALLBACK_MIN_INTERVAL_SEC` (default `12`)
- Optional runtime workflow settings:
  - `EMPTY_UNIVERSE_HALT_AFTER` (default `3`): number of consecutive empty-universe scans before the workflow raises an error
  - `SCREENER_URL`: override the default Screener.in URL used by the Custom Screener universe
  - `LOG_JSON` (default `1`): set to `0`, `false`, or `no` for human-readable stdout logs instead of JSON
  - `DATA_CACHE_DIR` (default `data/cache`): market-data cache directory
- Optimizer settings:
  - Optimization windows are hardcoded constants near the top of `optimizer.py`: `TRAIN_START = "2019-01-01"`, `TRAIN_END = "2023-12-31"`, `TEST_START = "2024-01-01"`, and `TEST_END = "2024-12-31"`. To change the out-of-sample end date, edit `TEST_END` and re-run the optimizer; there is no environment-variable override (in particular, `OPTIMIZER_OOS_CUTOFF` is not read by any source file).
  - Environment variables read by `optimizer.py`: `OPTUNA_N_JOBS` (default `1`; values other than `1` are forced back to `1` with a warning), `OPTUNA_SEED` (optional integer seed for the TPE sampler), and `OPTUNA_STORAGE` (default `sqlite:///data/optuna_study.db?timeout=30`).
- Ensure the local data directories used by the project are present/writable (for caches, downloaded market data, and generated artifacts under `data/`).

## Running the Daily Workflow

Use `daily_workflow.py` for the end-to-end daily run. Use `--paper` mode for paper-trading/simulation workflows.
When you reject previewed trades in the CLI, the workflow still persists the
latest risk metadata (for example: consecutive failure counters, override
cooldowns, decay rounds, and absent-symbol tracking) so risk controls continue
from the most recent scan state rather than reverting to older values.

## Running Backtests

Backtests are launched from the daily workflow: run `python daily_workflow.py` and choose menu option `4` (Backtest), then select a universe and start date (the end date is today). `backtest_engine.py` is a library module (`BacktestResults`, `BacktestEngine`, `run_backtest`, `print_backtest_results`, and helpers) with no CLI entry point of its own.

For parameter search and out-of-sample validation, run `python optimizer.py` (options: `--universe`, `--in-memory`, `--study-name`). The winning parameters are written to `data/optimal_cfg.json`.

## Historical Universe Data

Survivorship-bias-free backtests on the Nifty 500 and NSE Total universes require point-in-time universe files:

- `data/historical_nifty500.parquet`
- `data/historical_nse_total.parquet`

Each file must have a `DatetimeIndex` named `date` (one row per snapshot/effective date) and a `tickers` column containing list-like collections of `.NS` NSE symbols for that date. Note that `User Guide.txt` (Production Notes) describes the required schema in detail.

Two bootstrap scripts are provided:

- `python build_historical_fallback.py [--universe {both,nifty500,nse_total}] [--start YYYY-MM-DD]` (defaults: `both`, `2015-01-01`) builds the point-in-time parquet files for both universes by combining Wayback Machine NSE snapshots with current/volume-gated data and fallback sources. Use this for a first-time bootstrap.
- `python historical_builder.py` builds the Nifty 500 PIT CSV/parquet from Wayback Machine archives of the official NSE Indices constituent CSV, falling back to `build_historical_fallback` when no local raw archive exists. NSE Total is skipped unless a raw NSE Total archive is already present. `python historical_builder.py --verify` checks an existing `data/historical_nifty500.parquet`.

## Testing

The test suite uses `pytest.ini` (`testpaths = .`), which runs coverage by default and enforces a 64% coverage floor (`--cov-fail-under=64`). From the repository root:

```bash
python -m pytest
python -m flake8 .
python -m mypy .
```

CI (`.github/workflows/ci.yml`) runs the same commands on Python 3.11 and 3.13.

## Disclaimer

This is a research/personal project and is **not** financial advice.
