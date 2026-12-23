"""
momentum_engine.py — Institutional Risk Engine simulation core.

CVaR-constrained Mean-Variance optimizer integration with full transaction
cost modelling.  This module owns portfolio simulation, target construction,
rebalance execution, and shared risk helpers.  Configuration lives in
``momentum_config``, state serialization in ``momentum_state``, slippage
math in ``momentum_slippage``, and the OSQP optimizer in
``momentum_optimizer``; the public names of those modules remain importable
from here for backward compatibility.
"""

from __future__ import annotations

# OSQP must be imported BEFORE numpy/pandas on some Windows/3.13/NumPy2.x builds
# to avoid silent process termination due to ABI initialisation ordering.
import osqp  # noqa: F401 - pre-imported before numeric stack; also re-exported

import hashlib
import logging
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from momentum_config import (  # noqa: F401 - backward-compatible re-exports
    DEFAULT_MAX_ABSENT_PERIODS as DEFAULT_MAX_ABSENT_PERIODS,
    EPSILON,
    OptimizationError,
    OptimizationErrorType as OptimizationErrorType,
    UltimateConfig,
    absent_symbol_effective_price,
    get_adaptive_cvar_min_obs,
    to_bare as to_bare,
    to_ns as to_ns,
)
from momentum_slippage import (  # noqa: F401 - backward-compatible re-exports
    _compute_one_way_slip_rate_from_trade_value as _compute_one_way_slip_rate_from_trade_value,
    _compute_one_way_slip_rate_vectorized,
    _resolve_trade_notional as _resolve_trade_notional,
    compute_one_way_slip_rate,
)
from momentum_state import (  # noqa: F401 - backward-compatible re-exports
    PortfolioState,
    _as_bool_flag as _as_bool_flag,
    _as_nonneg_int as _as_nonneg_int,
    _as_optional_nonneg_int as _as_optional_nonneg_int,
    _deserialize_field as _deserialize_field,
    _deserialize_vol_hist as _deserialize_vol_hist,
    _load_equity_hist_cap as _load_equity_hist_cap,
    _to_float_dict as _to_float_dict,
    _to_float_list as _to_float_list,
    _to_int_dict as _to_int_dict,
    _to_str_dict as _to_str_dict,
)

if TYPE_CHECKING:
    from momentum_optimizer import InstitutionalRiskEngine

logger = logging.getLogger(__name__)


# ─── Ghost synthesis determinism cache ───────────────────────────────────────
# Benign race note: concurrent first-write races can occur when two threads
# compute the same symbol seed at once, but the value is deterministic from
# SHA-256(sym), so both writers store the same integer.
_GHOST_SEED_CACHE: Dict[str, int] = {}


def _ghost_seed_for(sym: str) -> int:
    """Return a deterministic integer seed for a given symbol, cached per process."""
    if sym not in _GHOST_SEED_CACHE:
        # 63-bit seed reduces cross-symbol collision probability; capped at
        # 2**63 to stay within np.int64 range.
        _GHOST_SEED_CACHE[sym] = int(hashlib.sha256(sym.encode()).hexdigest()[:16], 16) % (2 ** 63)
    return _GHOST_SEED_CACHE[sym]


@dataclass
class Trade:
    """
    Detailed record of an executed transaction within a rebalance.

    Attributes:
        symbol (str): NSE ticker symbol (without exchange suffix).
        date (pd.Timestamp): Execution date/time.
        delta_shares (int): Absolute change in share count.
        exec_price (float): Final matched price after haircut/slippage.
        slip_cost (float): Estimated notional impact of the trade.
        direction (str): 'BUY' or 'SELL'.
    """
    symbol:       str
    date:         pd.Timestamp
    delta_shares: int
    exec_price:   float
    slip_cost:    float
    direction:    str          # "BUY" | "SELL"


@dataclass
class RebalanceContext:
    active_symbols: List[str]
    log_rets: pd.DataFrame
    valuation_prices: np.ndarray
    exec_prices: np.ndarray
    pv: float
    adv_vector: np.ndarray
    prev_weights: Dict[str, float]
    regime_score: float
    gross_exposure: float
    sector_labels: Optional[np.ndarray]
    cfg: UltimateConfig
    state: PortfolioState
    rebalance_date: pd.Timestamp
    scenario_losses: Optional[np.ndarray] = None
    engine: Optional["InstitutionalRiskEngine"] = None
    trade_log: Optional[List["Trade"]] = None
    first_day_exclude_mask: Optional[np.ndarray] = None
    precomputed_fast_ema: Optional[np.ndarray] = None
    precomputed_slow_ema: Optional[np.ndarray] = None
    log_rets_full_arr: Optional[np.ndarray] = None
    log_rets_full_index: Optional[pd.Index] = None
    log_rets_full_columns: Optional[List[str]] = None
    log_rets_full_end: Optional[int] = None


@dataclass
class RebalancePipelineResult:
    total_slippage: float
    applied_decay: bool
    optimization_succeeded: bool
    soft_cvar_breach: bool
    target_weights: np.ndarray
    forced_to_cash: bool = False
    force_cash_reason: str = ""


def _build_scenario_losses(log_rets: pd.DataFrame, active_symbols: List[str], cfg: UltimateConfig) -> np.ndarray:
    window = min(len(log_rets), cfg.CVAR_LOOKBACK)
    return -(log_rets.iloc[-window:].reindex(columns=active_symbols, fill_value=0.0).values)


def _materialize_full_log_rets(
    ctx: RebalanceContext, symbols: List[str]
) -> Optional[pd.DataFrame]:
    """Build a full-history return frame for selected symbols when available.

    Backtest runs pass a bounded trailing window as ``ctx.log_rets`` to avoid a
    full active-universe copy per rebalance, along with the raw full return
    array.  Consumers that need complete history for only a few selected
    symbols (optimizer covariance, CVaR ffill boundary) can reconstruct just
    those columns through this helper.  Returns None when no source is set so
    standalone/daily callers keep using ``ctx.log_rets`` unchanged.
    """
    if (
        ctx.log_rets_full_arr is None
        or ctx.log_rets_full_index is None
        or ctx.log_rets_full_columns is None
        or ctx.log_rets_full_end is None
    ):
        return None
    col_to_idx = {
        sym: i for i, sym in enumerate(ctx.log_rets_full_columns)
    }
    present = [
        sym for sym in symbols
        if sym in col_to_idx
    ]
    end = min(
        int(ctx.log_rets_full_end),
        len(ctx.log_rets_full_index),
        int(ctx.log_rets_full_arr.shape[0]),
    )
    if present:
        positions = [col_to_idx[sym] for sym in present]
        full = pd.DataFrame(
            ctx.log_rets_full_arr[:end, positions],
            index=ctx.log_rets_full_index[:end],
            columns=present,
        )
    else:
        full = pd.DataFrame(index=ctx.log_rets_full_index[:end])
    if list(symbols) != present:
        full = full.reindex(columns=list(symbols), fill_value=np.nan)
    return full


def build_sector_labels(
    active_symbols: List[str], sector_map: Optional[dict]
) -> Optional[np.ndarray]:
    """Map symbols to compact integer sector labels.

    Accepts either sector-name string values (e.g. ``{"RELIANCE": "Energy"}``)
    or already-integer labels (e.g. ``{"RELIANCE": 0}``). String sector names
    are mapped to deterministic compact indices; unknown/missing labels (and
    ``"Unknown"``) map to ``-1``. Returns ``None`` when no sector map is given.
    """
    if not sector_map:
        return None
    raw_labels = [sector_map.get(sym, "Unknown") for sym in active_symbols]
    int_labels = [
        int(v) for v in raw_labels
        if isinstance(v, (int, np.integer)) and not isinstance(v, bool)
    ]
    if len(int_labels) == len(raw_labels):
        return np.array(int_labels, dtype=int)
    known_sectors = sorted(
        {v for v in raw_labels if isinstance(v, str) and v and v != "Unknown"}
    )
    string_offset = max(0, max(int_labels, default=-1) + 1)
    sec_idx = {
        s: string_offset + i for i, s in enumerate(known_sectors)
    }
    return np.array(
        [
            int(v) if isinstance(v, (int, np.integer)) and not isinstance(v, bool)
            else sec_idx.get(v, -1) if isinstance(v, str) and v != "Unknown" else -1
            for v in raw_labels
        ],
        dtype=int,
    )


def run_rebalance_pipeline(ctx: RebalanceContext) -> RebalancePipelineResult:
    cfg = ctx.cfg
    state = ctx.state
    apply_decay = False
    force_full_cash = False
    soft_cvar_breach = False
    optimization_succeeded = False
    target_weights = np.zeros(len(ctx.active_symbols), dtype=float)
    sel_idx: List[int] = []

    adaptive_min = get_adaptive_cvar_min_obs(cfg)
    realised_cvar = state.realised_cvar(cfg=cfg) if len(state.equity_hist) >= adaptive_min else 0.0
    state.update_exposure(ctx.regime_score, realised_cvar, cfg, gross_exposure=ctx.gross_exposure)

    if state.shares:
        full_held_log_rets = _materialize_full_log_rets(
            ctx, list(state.shares.keys())
        )
        book_cvar = compute_book_cvar(
            state, ctx.valuation_prices, ctx.active_symbols, ctx.log_rets, cfg,
            cvar_source_log_rets=full_held_log_rets,
        )
        hard_threshold = cfg.CVAR_DAILY_LIMIT * getattr(cfg, "CVAR_HARD_BREACH_MULTIPLIER", 1.5)
        if book_cvar > hard_threshold:
            apply_decay = True
            force_full_cash = True
            state.consecutive_failures += 1
            activate_override_on_stress(state, cfg)
        elif book_cvar > cfg.CVAR_DAILY_LIMIT + 1e-6:
            soft_cvar_breach = True

    apply_decay_on_error = False
    if not force_full_cash:
        from signals import generate_signals, SignalGenerationError
        try:
            raw_daily, _adj_scores, sel_idx, _gate_counts = generate_signals(
                ctx.log_rets,
                ctx.adv_vector,
                cfg,
                prev_weights=ctx.prev_weights,
                precomputed_fast_ema=ctx.precomputed_fast_ema,
                precomputed_slow_ema=ctx.precomputed_slow_ema,
            )
            if sel_idx:
                sel_symbols = [ctx.active_symbols[i] for i in sel_idx]
                prev_w = np.array([ctx.prev_weights.get(sym, 0.0) for sym in ctx.active_symbols])
                if ctx.engine is not None:
                    _engine = ctx.engine
                else:
                    from momentum_optimizer import InstitutionalRiskEngine

                    _engine = InstitutionalRiskEngine(cfg)
                historical_returns = _materialize_full_log_rets(ctx, sel_symbols)
                if historical_returns is None:
                    historical_returns = ctx.log_rets[sel_symbols]
                weights_sel = _engine.optimize(
                    expected_returns=raw_daily[sel_idx],
                    historical_returns=historical_returns,
                    execution_date=ctx.rebalance_date,
                    adv_shares=ctx.adv_vector[sel_idx],
                    prices=ctx.valuation_prices[sel_idx],
                    portfolio_value=ctx.pv,
                    prev_w=prev_w[sel_idx],
                    exposure_multiplier=state.exposure_multiplier,
                    sector_labels=ctx.sector_labels[sel_idx] if ctx.sector_labels is not None else None,
                )
                target_weights[sel_idx] = weights_sel
                optimization_succeeded = True
                state.consecutive_failures = 0
                state.decay_rounds = 0
            elif state.shares:
                apply_decay = True
        except (OptimizationError, SignalGenerationError, ValueError):
            apply_decay_on_error = True
    if apply_decay_on_error:
        apply_decay = True

    exhaust_decay = False
    if apply_decay and not optimization_succeeded:
        if force_full_cash or state.decay_rounds >= cfg.MAX_DECAY_ROUNDS:
            target_weights = np.zeros(len(ctx.active_symbols), dtype=float)
            exhaust_decay = True
        else:
            target_weights = compute_decay_targets(state, sel_idx, ctx.active_symbols, cfg, current_prices=ctx.valuation_prices, pv=ctx.pv)
            if np.all(np.abs(target_weights) < 1e-12):
                exhaust_decay = True

    # Apply first-day exclusion mask: zero out target weights for newly listed
    # symbols that have no valid open price, preventing erroneous entry trades.
    if ctx.first_day_exclude_mask is not None and ctx.first_day_exclude_mask.any():
        target_weights = target_weights.copy()
        target_weights[ctx.first_day_exclude_mask] = 0.0

    scenario_losses = ctx.scenario_losses
    if not exhaust_decay and scenario_losses is None:
        scenario_losses = _build_scenario_losses(ctx.log_rets, ctx.active_symbols, cfg)

    forced_to_cash = bool(force_full_cash or exhaust_decay)
    force_cash_reason = (
        "book_cvar_breach" if force_full_cash else
        "max_decay_rounds" if exhaust_decay else
        ""
    )

    total_slippage = execute_rebalance(
        state,
        target_weights,
        ctx.exec_prices,
        ctx.active_symbols,
        cfg,
        adv_shares=ctx.adv_vector,
        date_context=ctx.rebalance_date,
        trade_log=ctx.trade_log,
        apply_decay=apply_decay and not exhaust_decay,
        scenario_losses=None if exhaust_decay else scenario_losses,
        force_rebalance_trades=soft_cvar_breach,
    ) if (optimization_succeeded or apply_decay) else 0.0

    if forced_to_cash:
        state.decay_rounds = 0

    return RebalancePipelineResult(
        total_slippage=total_slippage,
        applied_decay=apply_decay,
        optimization_succeeded=optimization_succeeded,
        soft_cvar_breach=soft_cvar_breach,
        target_weights=target_weights,
        forced_to_cash=forced_to_cash,
        force_cash_reason=force_cash_reason,
    )


def activate_override_on_stress(state: PortfolioState, cfg: UltimateConfig) -> None:
    """Manually trigger a risk override, halving exposure and starting a cooldown period."""
    state.override_active = True
    cooldown = int(cfg.OVERRIDE_COOLDOWN_PERIODS) if cfg and hasattr(cfg, "OVERRIDE_COOLDOWN_PERIODS") else 4
    state.override_cooldown = max(state.override_cooldown, cooldown)
    state.exposure_multiplier = float(max(cfg.MIN_EXPOSURE_FLOOR, state.exposure_multiplier * 0.5))


# ─── Execution ────────────────────────────────────────────────────────────────

def _compute_pv_exec(
    state: PortfolioState,
    prices: np.ndarray,
    active_symbols: List[str],
    cfg: UltimateConfig,
    symbols_to_force_close: Set[str],
) -> Tuple[float, float]:
    """
    Calculate the execution-time Portfolio Value (PV).
    Determines both current PV and T-1 PV using execution prices.

    Args:
        state (PortfolioState): Current portfolio holdings.
        prices (np.ndarray): Execution prices for active symbols.
        active_symbols (List[str]): Symbols in the current optimization matrix.
        cfg (UltimateConfig): Config for absence modeling.
        symbols_to_force_close (Set[str]): Symbols being liquidated.

    Returns:
        Tuple: (pv_exec, pv_t1).
    """
    active_idx = {sym: i for i, sym in enumerate(active_symbols)}
    absent_snapshot: Dict[str, int] = dict(state.absent_periods)
    t1_price_snapshot: Dict[str, float] = dict(state.last_known_prices)
    pv_t1 = state.cash
    pv_exec = state.cash

    for sym, n_shares in state.shares.items():
        if sym in active_idx:
            px_exec = float(prices[active_idx[sym]])
            px_t1 = float(t1_price_snapshot.get(sym, 0.0))
            pv_exec += n_shares * px_exec
            pv_t1 += n_shares * px_t1
        elif sym not in symbols_to_force_close:
            px_exec = absent_symbol_effective_price(
                state.last_known_prices.get(sym, 0.0),
                state.absent_periods.get(sym, 0),
                cfg.MAX_ABSENT_PERIODS,
            )
            px_t1 = absent_symbol_effective_price(
                state.last_known_prices.get(sym, 0.0),
                absent_snapshot.get(sym, 0),
                cfg.MAX_ABSENT_PERIODS,
            )
            pv_exec += n_shares * px_exec
            pv_t1 += n_shares * px_t1
    return pv_exec, pv_t1


def _compute_desired_shares(
    target_weights: np.ndarray,
    prices: np.ndarray,
    pv_exec: float,
    adv_shares: Optional[np.ndarray],
    cfg: UltimateConfig,
    active_symbols: Optional[List[str]] = None,
    current_shares: Optional[Dict[str, int]] = None,
    conviction_scores: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, int], List[Tuple[int, str, float, float]]]:
    """
    Convert optimized target weights into integer share counts.
    Applies ADV caps and filters for valid targets (non-zero conviction).

    Args:
        target_weights (np.ndarray): Vector of floating point weights.
        prices (np.ndarray): Current execution prices.
        pv_exec (float): Portfolio value for sizing.
        adv_shares (Optional[np.ndarray]): Per-symbol liquidity limits.
        cfg (UltimateConfig): Configuration schema.
        active_symbols (Optional[List]): Symbol names.
        current_shares (Optional[Dict]): Existing holdings.
        conviction_scores (Optional[np.ndarray]): Alpha/signal scores for ranking.

    Returns:
        Tuple: (Map of symbol to shares, List of (index, symbol, price, score) for buy allocation).
    """
    desired_shares: Dict[str, int] = {}
    valid_targets: List[Tuple[int, str, float, float]] = []
    symbols = active_symbols if active_symbols is not None else [str(i) for i in range(len(target_weights))]
    current_shares = current_shares or {}
    for i, sym in enumerate(symbols):
        w = round(float(target_weights[i]), 10)
        if not np.isfinite(w):
            w = 0.0
        price = max(float(prices[i]), 1e-6)
        old_s = current_shares.get(sym, 0)
        current_notional = old_s * price
        s = _desired_shares_from_weight(w, pv_exec, current_notional, old_s, price)
        s = _apply_adv_share_cap(s, old_s, w, current_notional, pv_exec, price, adv_shares, i, cfg)

        desired_shares[sym] = s
        if s > 0:
            score = float(conviction_scores[i]) if conviction_scores is not None and i < len(conviction_scores) else w
            valid_targets.append((i, sym, price, score))
    return desired_shares, valid_targets


def _desired_shares_from_weight(
    target_weight: float,
    pv_exec: float,
    current_notional: float,
    old_shares: int,
    price: float,
) -> int:
    """Calculate the integer share count required to reach a target weight."""
    if target_weight * pv_exec > current_notional:
        buy_notional = max(0.0, target_weight * pv_exec - current_notional)
        return old_shares + int(np.floor(buy_notional / max(price, 1e-9)))
    return int(np.floor(target_weight * pv_exec / price))


def _apply_adv_share_cap(
    shares: int,
    old_shares: int,
    target_weight: float,
    current_notional: float,
    pv_exec: float,
    price: float,
    adv_shares: Optional[np.ndarray],
    index: int,
    cfg: UltimateConfig,
) -> int:
    """Enforce liquidity constraints by capping total holdings at a percentage of ADV."""
    if adv_shares is None or index >= len(adv_shares):
        return shares
    adv_notional = float(adv_shares[index])
    if not np.isfinite(adv_notional) or adv_notional <= 0:
        return shares
    max_adv_shares = int(np.floor((adv_notional * cfg.MAX_ADV_PCT) / price))
    capped = min(shares, max_adv_shares)
    current_weight = current_notional / max(pv_exec, 1.0)
    if capped < old_shares and target_weight >= current_weight:
        return old_shares
    return capped


def _apply_drift_gate(
    desired_shares: Dict[str, int],
    current_shares: Dict[str, int],
    target_weights: np.ndarray,
    prices: np.ndarray,
    pv_exec: float,
    cfg: UltimateConfig,
    active_symbols: List[str],
) -> Tuple[Dict[str, int], set[str]]:
    """
    Apply a drift tolerance gate to minimize unnecessary small trades.
    If the intended weight change is below a threshold, holdings are kept as-is.

    Args:
        desired_shares (Dict[str, int]): Proposed share counts.
        current_shares (Dict[str, int]): Existing share counts.
        target_weights (np.ndarray): Target weight vector.
        prices (np.ndarray): Asset prices.
        pv_exec (float): Portfolio value.
        cfg (UltimateConfig): Config for DRIFT_TOLERANCE.
        active_symbols (List[str]): List of active symbol names.

    Returns:
        Tuple: (Updated share counts, set of symbols that were gated).
    """
    drift_threshold = cfg.DRIFT_TOLERANCE
    drift_gated_syms: set[str] = set()
    active_idx = {sym: i for i, sym in enumerate(active_symbols)}
    for sym in active_symbols:
        if sym not in desired_shares:
            continue
        old_s = current_shares.get(sym, 0)
        s = desired_shares.get(sym, 0)
        i = active_idx[sym]
        price = max(float(prices[i]), 1e-6)
        if old_s > 0 and s > 0 and s != old_s:
            w_target = float(target_weights[i]) if np.isfinite(target_weights[i]) else 0.0
            w_current = (old_s * price) / max(pv_exec, 1.0)
            intended_change = abs(w_target - w_current)
            if intended_change < drift_threshold:
                desired_shares[sym] = old_s
                drift_gated_syms.add(sym)
    return desired_shares, drift_gated_syms


def _allocate_residual_cash(
    residual_budget: float,
    valid_targets: List[Tuple[int, str, float, float]],
    conviction_scores: Optional[np.ndarray],
    prices: np.ndarray,
    cfg: UltimateConfig,
) -> Dict[str, int]:
    """
    Distribute unallocated cash among buy candidates based on conviction scores.
    Maximizes capital efficiency by filling fractional weight gaps.

    Args:
        residual_budget (float): Remaining cash to deploy.
        valid_targets (List): Candidates for additional buying.
        conviction_scores (Optional[np.ndarray]): Ranking scores.
        prices (np.ndarray): Asset prices.
        cfg (UltimateConfig): Config overrides.

    Returns:
        Dict: Incremental shares to add for each symbol.
    """
    if residual_budget <= 0 or not valid_targets:
        return {}
    allocations: Dict[str, int] = {}
    total_score = 0.0
    for i, sym, _, score in valid_targets:
        score_i = float(conviction_scores[i]) if conviction_scores is not None and i < len(conviction_scores) else float(score)
        total_score += max(score_i, 0.0)
        allocations[sym] = 0
    if total_score <= 0:
        return allocations
    for i, sym, price, score in valid_targets:
        score_i = float(conviction_scores[i]) if conviction_scores is not None and i < len(conviction_scores) else float(score)
        budget = residual_budget * (max(score_i, 0.0) / total_score)
        allocations[sym] = int(budget // max(float(price), 1e-9))
    return allocations


def _collect_force_close_symbols(
    state: PortfolioState,
    prices: Dict[str, float],
    cfg: UltimateConfig,
    absence_threshold: int,
) -> set[str]:
    """Collect symbols to force-close after prolonged universe absence."""
    to_close: set[str] = set()
    for sym in list(state.shares.keys()):
        if sym in prices:
            continue
        count = state.absent_periods.get(sym, 0) + 1
        state.absent_periods[sym] = count
        if count >= absence_threshold:
            import logging
            logging.getLogger(__name__).warning(
                "execute_rebalance: %s absent for %d consecutive periods "
                "(≥ MAX_ABSENT_PERIODS=%d) — treating as delisted; closing position.",
                sym, count, absence_threshold,
            )
            to_close.add(sym)
    return to_close


def _resolve_trade_timestamp(date_context: Any) -> pd.Timestamp:
    """Resolve the trade timestamp, defaulting to current UTC (tz-naive)."""
    if date_context is not None:
        return pd.Timestamp(date_context)
    return pd.Timestamp.now("UTC").replace(tzinfo=None)


def _refresh_prices_and_absence_marks(
    state: PortfolioState,
    prices: np.ndarray,
    active_idx: Dict[str, int],
) -> np.ndarray:
    """Refresh local prices and clear absence counters for active symbols.

    Args:
        state (PortfolioState): Portfolio state updated in place.
        prices (np.ndarray): Raw execution prices for active symbols.
        active_idx (Dict[str, int]): Active symbol to vector index mapping.

    Returns:
        np.ndarray: Active-symbol prices with finite fallbacks applied.

    Raises:
        Exception: Propagates unexpected runtime or numeric conversion errors.
    """
    local_prices_out = np.array(prices, dtype=float, copy=True)
    for sym, i in active_idx.items():
        px = float(local_prices_out[i])
        if np.isfinite(px) and px > 0:
            state.last_known_prices[sym] = px
        else:
            px = float(state.last_known_prices.get(sym, 0.0))
        local_prices_out[i] = px
        state.absent_periods.pop(sym, None)
    return local_prices_out


def _liquidate_to_cash_on_decay_breach(
    state: PortfolioState,
    target_weights: np.ndarray,
    active_symbols: List[str],
    active_idx: Dict[str, int],
    local_prices: np.ndarray,
    symbols_to_force_close: Set[str],
    cfg: UltimateConfig,
    scenario_losses: np.ndarray,
    pv_exec: float,
    total_slippage: float,
    date_context: Any,
    trade_log: Optional[List[Trade]],
) -> Optional[float]:
    """Liquidate the whole book when post-decay CVaR breaches the hard limit.

    Returns the rounded total slippage when a full liquidation was executed,
    or ``None`` when the portfolio may continue rebalancing.
    """
    decay_check_w = np.maximum(target_weights[:len(active_symbols)], 0.0).astype(float)
    gross_w = float(np.sum(decay_check_w))

    if gross_w <= 1e-6 or scenario_losses.shape[1] != len(active_symbols):
        return None

    # Normalise decay_check_w to unit sum before computing portfolio_losses so
    # the CVaR is a pure return fraction.  Force-close positions inflate
    # pv_exec but are not represented in decay_check_w, so leaving gross_w < 1
    # would understate losses as a fraction of portfolio value and potentially
    # allow deployment when the hard limit should have triggered liquidation.
    normalised_w = decay_check_w / gross_w
    portfolio_losses = scenario_losses @ normalised_w
    T_sc      = len(portfolio_losses)
    tail_n    = max(1, int(np.floor(T_sc * (1.0 - cfg.CVAR_ALPHA))))
    tail_mean = float(np.mean(np.sort(portfolio_losses)[-tail_n:]))

    hard_limit = cfg.CVAR_DAILY_LIMIT * getattr(cfg, "CVAR_HARD_BREACH_MULTIPLIER", 1.5)

    if tail_mean <= hard_limit + EPSILON:
        return None

    logger.error(
        "execute_rebalance: POST-DECAY CVaR %.4f%% exceeds hard limit %.4f%%. "
        "Liquidating all positions to cash.",
        tail_mean * 100, hard_limit * 100,
    )
    exit_slip_rate = cfg.ROUND_TRIP_SLIPPAGE_BPS / 20000.0
    for sym, n_shares in state.shares.items():
        if sym in symbols_to_force_close:
            px_exec = absent_symbol_effective_price(
                float(state.last_known_prices.get(sym, 0.0)),
                state.absent_periods.get(sym, 0),
                cfg.MAX_ABSENT_PERIODS,
            )
        elif sym in active_idx:
            px_exec = float(local_prices[active_idx[sym]])
        else:
            # GHOST or off-universe symbol: preserve unless explicitly force-closed.
            continue

        if px_exec > 0 and n_shares > 0:
            # Full liquidation returns before Phase 2, so any force-close
            # candidate excluded from Phase 1 must have its proceeds restored
            # here exactly once.  Active/retained names are already included in
            # pv_exec; only symbols explicitly excluded from Phase 1 need this.
            if sym in symbols_to_force_close:
                pv_exec += n_shares * px_exec
            slip            = n_shares * px_exec * exit_slip_rate
            total_slippage += slip
            if trade_log is not None:
                trade_log.append(
                    Trade(
                        sym,
                        _resolve_trade_timestamp(date_context),
                        -n_shares,
                        px_exec,
                        slip,
                        "SELL",
                    )
                )
    state.weights      = {}
    state.shares       = {}
    state.entry_prices = {}
    state.cash         = max(0.0, round(pv_exec - total_slippage, 10))
    state.decay_rounds = 0
    state.consecutive_failures = 0
    return round(total_slippage, 10)


def _apply_drift_filter(
    desired_shares: Dict[str, int],
    valid_targets: List[Tuple[int, str, float, float]],
    state: PortfolioState,
    target_weights: np.ndarray,
    local_prices: np.ndarray,
    pv_exec: float,
    cfg: UltimateConfig,
    active_symbols: List[str],
    force_rebalance_trades: bool,
) -> Tuple[Dict[str, int], List[Tuple[int, str, float, float]]]:
    """Apply the drift gate unless the caller forces rebalancing trades."""
    if force_rebalance_trades:
        return desired_shares, valid_targets
    desired_shares, drift_gated_syms = _apply_drift_gate(
        desired_shares=desired_shares,
        current_shares=state.shares,
        target_weights=target_weights,
        prices=local_prices,
        pv_exec=pv_exec,
        cfg=cfg,
        active_symbols=active_symbols,
    )
    # Remove gated symbols from valid_targets so the residual cash allocator
    # cannot issue tiny top-up trades that the drift gate explicitly blocked.
    if drift_gated_syms:
        valid_targets = [vt for vt in valid_targets if vt[1] not in drift_gated_syms]
    return desired_shares, valid_targets


def _deploy_residual_cash(
    desired_shares: Dict[str, int],
    valid_targets: List[Tuple[int, str, float, float]],
    target_weights: np.ndarray,
    active_symbols: List[str],
    local_prices: np.ndarray,
    pv_exec: float,
    adv_shares: Optional[np.ndarray],
    cfg: UltimateConfig,
) -> None:
    """Distribute residual cash across valid buy targets, mutating desired_shares.

    Iterates passes so cash left over from integer-share rounding is redeployed
    against remaining headroom and ADV caps.
    """
    base_notional = sum(
        desired_shares.get(sym, 0) * max(float(local_prices[i]), 1e-6)
        for i, sym in enumerate(active_symbols)
    )
    residual_cash = max(0.0, pv_exec - base_notional)
    if not valid_targets or residual_cash <= 0:
        return

    eligible = {
        sym: {"i": i, "price": price, "w": float(target_weights[i])}
        for i, sym, price, _ in valid_targets
        if np.isfinite(target_weights[i]) and target_weights[i] > 0
    }

    while eligible and residual_cash > 0:
        total_eligible_w = sum(data["w"] for data in eligible.values())
        if total_eligible_w < 1e-8:
            break

        shares_bought_this_pass = 0
        to_remove = []
        eligible_syms = list(eligible.keys())
        prices_arr = np.array([eligible[s]["price"] for s in eligible_syms], dtype=float)
        weights_arr = np.array([eligible[s]["w"] for s in eligible_syms], dtype=float)
        idx_arr = np.array([int(eligible[s]["i"]) for s in eligible_syms], dtype=int)
        cash_entitlements = (weights_arr / total_eligible_w) * residual_cash
        adv_limits_arr = np.full(len(eligible_syms), np.iinfo(np.int64).max, dtype=np.int64)
        if adv_shares is not None:
            adv_notional_arr = adv_shares[idx_arr].astype(float)
        else:
            adv_notional_arr = np.full(len(eligible_syms), np.nan, dtype=float)
        slip_rates = _compute_one_way_slip_rate_vectorized(
            cfg=cfg,
            portfolio_value=pv_exec,
            adv_notional=adv_notional_arr,
            trade_notional=cash_entitlements,
        )
        effective_prices = prices_arr * (1.0 + slip_rates)
        extra_shares = np.floor(cash_entitlements / np.maximum(effective_prices, 1e-9)).astype(int)
        current_shares_arr = np.array([desired_shares[s] for s in eligible_syms], dtype=int)
        headroom_notional = cfg.MAX_SINGLE_NAME_WEIGHT * pv_exec - current_shares_arr * prices_arr
        headroom_arr = np.maximum(0, np.floor(headroom_notional / np.maximum(effective_prices, 1e-9)).astype(int))
        if adv_shares is not None:
            valid_adv_mask = np.isfinite(adv_notional_arr) & (adv_notional_arr > 0)
            max_adv_total = np.zeros(len(eligible_syms), dtype=int)
            max_adv_total[valid_adv_mask] = np.floor(
                (adv_notional_arr[valid_adv_mask] * cfg.MAX_ADV_PCT) / np.maximum(effective_prices[valid_adv_mask], 1e-9)
            ).astype(int)
            adv_limits_arr = np.maximum(0, max_adv_total - current_shares_arr)
        capped_extra = np.minimum(extra_shares, np.minimum(headroom_arr, adv_limits_arr))
        capped_extra = np.maximum(capped_extra, 0)

        for pos, sym in enumerate(eligible_syms):
            actual_extra = int(capped_extra[pos])
            eff_px = float(effective_prices[pos])
            if actual_extra > 0:
                desired_shares[sym] += actual_extra
                residual_cash -= actual_extra * eff_px
                shares_bought_this_pass += actual_extra
            if actual_extra >= int(min(headroom_arr[pos], adv_limits_arr[pos])) or eff_px > residual_cash:
                to_remove.append(sym)

        for sym in to_remove:
            eligible.pop(sym, None)

        if shares_bought_this_pass == 0:
            break


def _execute_active_trades(
    state: PortfolioState,
    local_prices: np.ndarray,
    active_symbols: List[str],
    desired_shares: Dict[str, int],
    adv_shares: Optional[np.ndarray],
    pv_exec: float,
    cfg: UltimateConfig,
    date_context: Any,
    trade_log: Optional[List[Trade]],
    new_weights: Dict[str, float],
    new_shares: Dict[str, int],
    new_entry_prices: Dict[str, float],
) -> Tuple[float, float]:
    """Execute desired share changes for active symbols.

    Mutates the output dictionaries and dividend ledger in place; returns the
    slippage and actual-notional contributions of this stage.
    """
    total_slippage = 0.0
    actual_notional = 0.0
    for i, sym in enumerate(active_symbols):
        price = max(float(local_prices[i]), 1e-6)
        old_s = state.shares.get(sym, 0)
        s = desired_shares.get(sym, 0)

        if s > 0 or old_s > 0:
            delta = s - old_s
            trade_not = abs(delta) * price

            slip_rate = compute_one_way_slip_rate(
                cfg=cfg,
                portfolio_value=pv_exec,
                adv_notional=float(adv_shares[i]) if adv_shares is not None else None,
                trade_notional=trade_not,
            )

            # Slippage is the one-way cost on the traded notional, deducted
            # from cash once.  The same rate scales the entry-price basis for
            # newly opened or increased positions.
            slip = abs(delta) * price * slip_rate
            total_slippage += slip
            actual_notional += s * price

            if s > 0:
                new_weights[sym] = (s * price) / max(pv_exec, 1.0)
                new_shares[sym] = s
                if delta > 0:
                    if old_s == 0:
                        new_entry_prices[sym] = price * (1.0 + slip_rate)
                        marker_date = _resolve_trade_timestamp(date_context).strftime("%Y-%m-%d")
                        state.dividend_ledger[sym] = f"{marker_date}:0.00000000"
                    else:
                        old_basis = new_entry_prices.get(sym, price)
                        new_entry_prices[sym] = (old_basis * old_s + price * (1.0 + slip_rate) * delta) / s

            if delta != 0 and trade_log is not None:
                trade_log.append(
                    Trade(
                        sym,
                        _resolve_trade_timestamp(date_context),
                        delta,
                        price,
                        slip,
                        "BUY" if delta > 0 else "SELL",
                    )
                )
    return total_slippage, actual_notional


def _carry_inactive_holdings(
    state: PortfolioState,
    active_idx: Dict[str, int],
    symbols_to_force_close: Set[str],
    cfg: UltimateConfig,
    new_weights: Dict[str, float],
    new_shares: Dict[str, int],
    new_entry_prices: Dict[str, float],
) -> float:
    """Carry off-universe holdings forward at haircut-adjusted prices."""
    actual_notional = 0.0
    for sym in state.shares:
        if sym not in active_idx and sym not in symbols_to_force_close:
            new_shares[sym] = state.shares[sym]
            new_weights[sym] = state.weights.get(sym, 0.0)
            new_entry_prices[sym] = state.entry_prices.get(sym, 0.0)
            actual_notional += new_shares[sym] * absent_symbol_effective_price(
                state.last_known_prices.get(sym, 0.0),
                state.absent_periods.get(sym, 0),
                cfg.MAX_ABSENT_PERIODS,
            )
    return actual_notional


def _force_close_positions(
    state: PortfolioState,
    symbols_to_force_close: Set[str],
    cfg: UltimateConfig,
    pv_exec: float,
    total_slippage: float,
    date_context: Any,
    trade_log: Optional[List[Trade]],
) -> Tuple[float, float]:
    """Close positions past MAX_ABSENT_PERIODS and return proceeds to cash.

    Execute the terminal close at the symbol's last known price so cash and
    trade logs reflect the actual forced liquidation level at the absence
    threshold, while earlier mark-to-market bars continue to use the haircut.
    """
    for sym in symbols_to_force_close:
        close_price = float(state.last_known_prices.get(sym, 0.0))
        n_shares = state.shares.get(sym, 0)
        if n_shares > 0:
            if close_price > 0:
                slip = n_shares * close_price * (cfg.ROUND_TRIP_SLIPPAGE_BPS / 20000.0)
                total_slippage += slip
                pv_exec += n_shares * close_price
                if trade_log is not None:
                    trade_log.append(
                        Trade(
                            sym,
                            _resolve_trade_timestamp(date_context),
                            -n_shares,
                            close_price,
                            slip,
                            "SELL",
                        )
                    )
            else:
                logger.error(
                    "execute_rebalance: force-close of %s (%d shares) has no last "
                    "known price — position removed at ₹0.",
                    sym, n_shares,
                )
                if trade_log is not None:
                    trade_log.append(
                        Trade(
                            sym,
                            _resolve_trade_timestamp(date_context),
                            -n_shares,
                            0.0,
                            0.0,
                            "SELL",
                        )
                    )
        state.absent_periods.pop(sym, None)
    return pv_exec, total_slippage


def _finalize_rebalance_state(
    state: PortfolioState,
    new_weights: Dict[str, float],
    new_shares: Dict[str, int],
    new_entry_prices: Dict[str, float],
    pv_exec: float,
    actual_notional: float,
    total_slippage: float,
) -> float:
    """Commit new holdings to state and return rounded total slippage."""
    for sym in list(new_entry_prices):
        if sym not in new_shares:
            del new_entry_prices[sym]

    state.weights      = new_weights
    state.shares       = new_shares
    state.entry_prices = new_entry_prices
    state.consecutive_failures = 0
    # Clamp cash at zero if slippage pushes raw cash marginally negative.
    raw_cash = pv_exec - actual_notional - total_slippage
    state.cash = max(0.0, round(raw_cash, 10))
    if raw_cash < -1e-6:
        logger.warning(
            "execute_rebalance: Slippage overshoot; raw cash would be %.4f",
            raw_cash
        )
    return round(total_slippage, 10)


def execute_rebalance(
    state:          PortfolioState,
    target_weights: np.ndarray,
    prices:         np.ndarray,
    active_symbols: List[str],
    cfg:            UltimateConfig,
    adv_shares:     Optional[np.ndarray] = None,
    date_context=None,
    trade_log:      Optional[List[Trade]] = None,
    apply_decay:    bool = False,
    scenario_losses: Optional[np.ndarray] = None,
    conviction_scores: Optional[np.ndarray] = None,
    force_rebalance_trades: bool = False,
) -> float:
    """
    Execute a portfolio rebalance, updating state in-place and logging trades.
    Implements a two-phase PV accounting strategy to handle force-closes and slippage.

    Args:
        state (PortfolioState): Mutable portfolio state to be updated.
        target_weights (np.ndarray): Optimized target weights (0.0 to 1.0).
        prices (np.ndarray): Execution prices for active symbols.
        active_symbols (List[str]): Symbols corresponding to the price/weight vectors.
        cfg (UltimateConfig): Configuration for slippage and caps.
        adv_shares (Optional[np.ndarray]): Average daily volume in shares.
        date_context (Any): Current simulation date index for logging.
        trade_log (Optional[List[Trade]]): List to append executed trades to.
        apply_decay (bool): If True, indicates a risk-reduction liquidation round.
        scenario_losses (Optional[np.ndarray]): Historical loss scenarios for CVaR check.
        conviction_scores (Optional[np.ndarray]): Signal/Alpha ranking for residual cash filling.
        force_rebalance_trades (bool): If True, bypasses the drift tolerance gate.

    Returns:
        float: Total slippage cost incurred during the rebalance.

    Raises:
        Exception: Propagates state-access or numeric errors during trading logic.
    """
    active_idx = {sym: i for i, sym in enumerate(active_symbols)}
    local_prices = _refresh_prices_and_absence_marks(state, prices, active_idx)
    price_dict = {sym: local_prices[i] for sym, i in active_idx.items()}
    symbols_to_force_close = _collect_force_close_symbols(state, price_dict, cfg, cfg.MAX_ABSENT_PERIODS)

    # Phase 1: build pv_exec excluding force-close candidates (see docstring).
    pv_exec, _ = _compute_pv_exec(state, local_prices, active_symbols, cfg, symbols_to_force_close)

    if apply_decay:
        state.decay_rounds += 1
        logger.info(
            "execute_rebalance: decay round %d/%d — executing caller gate-filtered targets.",
            state.decay_rounds, cfg.MAX_DECAY_ROUNDS,
        )

    target_weights = np.clip(
        np.where(np.isfinite(target_weights), target_weights, 0.0),
        0.0,
        cfg.MAX_SINGLE_NAME_WEIGHT,
    )

    new_weights:      Dict[str, float] = {}
    new_shares:       Dict[str, int]   = {}
    new_entry_prices: Dict[str, float] = dict(state.entry_prices)
    total_slippage = actual_notional = 0.0

    if apply_decay and scenario_losses is not None:
        liquidation_slip = _liquidate_to_cash_on_decay_breach(
            state=state,
            target_weights=target_weights,
            active_symbols=active_symbols,
            active_idx=active_idx,
            local_prices=local_prices,
            symbols_to_force_close=symbols_to_force_close,
            cfg=cfg,
            scenario_losses=scenario_losses,
            pv_exec=pv_exec,
            total_slippage=total_slippage,
            date_context=date_context,
            trade_log=trade_log,
        )
        if liquidation_slip is not None:
            return liquidation_slip

    desired_shares, valid_targets = _compute_desired_shares(
        target_weights=target_weights,
        prices=local_prices,
        pv_exec=pv_exec,
        adv_shares=adv_shares,
        cfg=cfg,
        active_symbols=active_symbols,
        current_shares=state.shares,
        conviction_scores=conviction_scores,
    )

    desired_shares, valid_targets = _apply_drift_filter(
        desired_shares=desired_shares,
        valid_targets=valid_targets,
        state=state,
        target_weights=target_weights,
        local_prices=local_prices,
        pv_exec=pv_exec,
        cfg=cfg,
        active_symbols=active_symbols,
        force_rebalance_trades=force_rebalance_trades,
    )

    _deploy_residual_cash(
        desired_shares=desired_shares,
        valid_targets=valid_targets,
        target_weights=target_weights,
        active_symbols=active_symbols,
        local_prices=local_prices,
        pv_exec=pv_exec,
        adv_shares=adv_shares,
        cfg=cfg,
    )

    active_slippage, active_notional = _execute_active_trades(
        state=state,
        local_prices=local_prices,
        active_symbols=active_symbols,
        desired_shares=desired_shares,
        adv_shares=adv_shares,
        pv_exec=pv_exec,
        cfg=cfg,
        date_context=date_context,
        trade_log=trade_log,
        new_weights=new_weights,
        new_shares=new_shares,
        new_entry_prices=new_entry_prices,
    )
    total_slippage += active_slippage
    actual_notional += active_notional

    actual_notional += _carry_inactive_holdings(
        state=state,
        active_idx=active_idx,
        symbols_to_force_close=symbols_to_force_close,
        cfg=cfg,
        new_weights=new_weights,
        new_shares=new_shares,
        new_entry_prices=new_entry_prices,
    )

    # Phase 2: force-close positions — proceeds added to pv_exec.
    pv_exec, total_slippage = _force_close_positions(
        state=state,
        symbols_to_force_close=symbols_to_force_close,
        cfg=cfg,
        pv_exec=pv_exec,
        total_slippage=total_slippage,
        date_context=date_context,
        trade_log=trade_log,
    )

    return _finalize_rebalance_state(
        state=state,
        new_weights=new_weights,
        new_shares=new_shares,
        new_entry_prices=new_entry_prices,
        pv_exec=pv_exec,
        actual_notional=actual_notional,
        total_slippage=total_slippage,
    )


# ─── Risk & Target Helpers ────────────────────────────────────────────────────

def compute_book_cvar(
    state:          PortfolioState,
    prices:         np.ndarray,
    active_symbols: List[str],
    hist_log_rets:  pd.DataFrame,
    cfg:            UltimateConfig,
    cvar_source_log_rets: Optional[pd.DataFrame] = None,
) -> float:
    """
    Calculate the current portfolio's Conditional Value-at-Risk (CVaR).
    Uses a historical simulation approach with ghost synthesis for symbols with insufficient history.

    Args:
        state (PortfolioState): Current holdings and volatility history.
        prices (np.ndarray): Mark-to-market prices for active symbols.
        active_symbols (List[str]): List of symbol names in the pricing vector.
        hist_log_rets (pd.DataFrame): Historical log returns for market assets.
        cfg (UltimateConfig): Configuration for lookbacks and confidence levels.

    Returns:
        float: Expected loss in the worst (1 - alpha)% of scenarios.

    Raises:
        Exception: Propagates numeric errors during ghost synthesis or tail calculation.
    """
    active_idx = {sym: i for i, sym in enumerate(active_symbols)}
    mtm_weights, pv = _build_mtm_weights_and_pv(state, prices, active_idx)

    if not np.isfinite(pv):
        return float("inf")
    if pv <= 1e-6:
        return 0.0

    held_syms = list(mtm_weights.keys())
    cvar_src = (
        cvar_source_log_rets
        if cvar_source_log_rets is not None
        else hist_log_rets
    )
    T_cvar = min(len(cvar_src), cfg.CVAR_LOOKBACK)
    rets = _prepare_cvar_returns(cvar_src, held_syms, T_cvar)
    _record_current_volatility(state, hist_log_rets, cfg)
    _apply_ghost_return_synthesis(state, rets, held_syms, active_idx, cfg)

    rets = rets.fillna(0.0)

    if len(rets) < 5:
        return 0.0

    w = np.array([mtm_weights[s] / pv for s in held_syms], dtype=float)
    portfolio_losses = -(rets.values @ w)

    sorted_losses = np.sort(portfolio_losses)
    tail_n        = max(1, int(np.floor(T_cvar * (1.0 - cfg.CVAR_ALPHA))))
    tail_mean     = float(np.mean(sorted_losses[-tail_n:]))

    return tail_mean


def _build_mtm_weights_and_pv(
    state: PortfolioState,
    prices: np.ndarray,
    active_idx: Dict[str, int],
) -> Tuple[Dict[str, float], float]:
    """
    Compute current mark-to-market valuations for the held portfolio.

    Args:
        state (PortfolioState): Current shares and last known prices.
        prices (np.ndarray): Vector of latest market prices.
        active_idx (Dict[str, int]): Index mapping symbols to price vector positions.

    Returns:
        Tuple[Dict[str, float], float]: (symbol_notionals_dict, total_portfolio_value).
    """
    mtm_weights: Dict[str, float] = {}
    pv = state.cash
    for sym, n_shares in state.shares.items():
        if sym in active_idx:
            px = float(prices[active_idx[sym]])
        else:
            px = state.last_known_prices.get(sym, 0.0)
        notional = n_shares * px
        mtm_weights[sym] = notional
        pv += notional
    return mtm_weights, pv


def _prepare_cvar_returns(hist_log_rets: pd.DataFrame, held_syms: List[str], t_cvar: int) -> pd.DataFrame:
    """
    Slice and fill historical log returns for CVaR evaluation.

    Args:
        hist_log_rets (pd.DataFrame): Wide matrix of historical log returns.
        held_syms (List[str]): Symbols currently in the portfolio or target universe.
        t_cvar (int): Tail lookback window size.

    Returns:
        pd.DataFrame: Sliced returns matrix with inf/nan handled.
    """
    if t_cvar < 0:
        rets = hist_log_rets.reindex(columns=held_syms, fill_value=np.nan)
        return rets.replace([np.inf, -np.inf], np.nan).ffill().iloc[-t_cvar:].copy()

    # Slice to the requested tail before reindexing/replacing so the full
    # history frame is never copied.  ffill across the lower boundary is
    # preserved by seeding any leading NaNs in the tail with the last finite
    # value from the preceding rows for just those columns.
    tail_rets = (
        hist_log_rets.iloc[-t_cvar:]
        .reindex(columns=held_syms, fill_value=np.nan)
        .replace([np.inf, -np.inf], np.nan)
    )
    if t_cvar > 0 and len(hist_log_rets) > t_cvar and not tail_rets.empty:
        leading_na = tail_rets.iloc[0].isna()
        if leading_na.any():
            cols = tail_rets.columns[leading_na]
            prefix_last = (
                hist_log_rets.iloc[:-t_cvar]
                .reindex(columns=cols, fill_value=np.nan)
                .replace([np.inf, -np.inf], np.nan)
                .ffill()
                .iloc[-1]
            )
            row0 = tail_rets.iloc[0].copy()
            row0.loc[cols] = row0.loc[cols].fillna(prefix_last)
            tail_rets.iloc[0] = row0
    return tail_rets.ffill().copy()


def _record_current_volatility(state: PortfolioState, hist_log_rets: pd.DataFrame, cfg: UltimateConfig) -> None:
    """Update volatility history buffers with latest rolling standard deviations."""
    vol_window = max(5, cfg.GHOST_VOL_LOOKBACK)
    if hist_log_rets.empty:
        return
    rolling_vol = (
        hist_log_rets.iloc[-vol_window:]
        .replace([np.inf, -np.inf], np.nan)
        .std()
        .dropna()
    )
    state.record_volatility(
        current_date=pd.Timestamp(hist_log_rets.index[-1]),
        vol_by_symbol={str(sym_key): float(max(vol, 1e-4)) for sym_key, vol in rolling_vol.items()},
        cap=cfg.CVAR_LOOKBACK,
    )


def _row_seeds_from_index(index: pd.Index, sym_base_seed: int) -> np.ndarray:
    """Generate daily-varying seeds for deterministic Monte Carlo synthesis."""
    if hasattr(index, "asi8"):
        idx = pd.DatetimeIndex(index)
        if idx.tz is None:
            idx_utc = idx.tz_localize("UTC")
        else:
            idx_utc = idx.tz_convert("UTC")
        days_since_epoch = (idx_utc.normalize().asi8 // np.int64(86_400 * 10 ** 9)).astype(np.int64)
    else:
        days_since_epoch = np.arange(len(index), dtype=np.int64)
    return np.uint64(sym_base_seed) ^ days_since_epoch.astype(np.uint64)


def _ghost_vol_series_for_symbol(
    state: PortfolioState,
    sym: str,
    index: pd.Index,
    cfg: UltimateConfig,
) -> np.ndarray:
    """Construct a volatility time-series for a ghost asset using last known values."""
    vol_series = np.full(len(index), float(cfg.GHOST_VOL_FALLBACK), dtype=float)
    sym_hist = list(state.vol_hist.get(sym, deque()))
    if not sym_hist:
        return vol_series
    hist_dates = [pd.Timestamp(d) for d, _ in sym_hist]
    hist_vals = [float(v) for _, v in sym_hist]
    for idx_row, row_date in enumerate(pd.DatetimeIndex(index)):
        nearest = None
        for j, d_hist in enumerate(hist_dates):
            if d_hist <= row_date:
                nearest = j
            else:
                break
        if nearest is not None:
            vol_series[idx_row] = max(hist_vals[nearest], cfg.GHOST_VOL_FALLBACK)
    return vol_series


def _apply_ghost_return_synthesis(
    state: PortfolioState,
    rets: pd.DataFrame,
    held_syms: List[str],
    active_idx: Dict[str, int],
    cfg: UltimateConfig,
) -> None:
    """Fill missing return data with synthetic normally distributed noise (Ghosting)."""
    ghost_mask = np.array([(s not in active_idx) or (s in rets.columns and rets[s].isna().all()) for s in held_syms])
    if not ghost_mask.any():
        return
    ghost_cols = sorted(s for s, is_ghost in zip(held_syms, ghost_mask, strict=True) if is_ghost)
    for sym in ghost_cols:
        daily_drift = float(cfg.GHOST_RET_DRIFT) / 252.0
        row_seeds = _row_seeds_from_index(rets.index, _ghost_seed_for(sym))
        vol_series = _ghost_vol_series_for_symbol(state, sym, rets.index, cfg)
        raw = np.array([np.random.default_rng(int(seed)).standard_normal() for seed in row_seeds], dtype=float)
        rets.loc[:, sym] = daily_drift + vol_series * raw


def compute_decay_targets(
    state:          PortfolioState,
    sel_idx:        List[int],
    active_symbols: List[str],
    cfg:            UltimateConfig,
    current_prices: Optional[np.ndarray] = None,
    pv:             Optional[float] = None,
) -> np.ndarray:
    """Compute decayed target weights for the gate-passing symbols.

    Prefer true mark-to-market weights derived from current prices and
    portfolio value rather than stale state.weights. For backward-compatible
    test and utility call sites that omit current_prices / pv, fall back to
    the persisted state.weights snapshot.
    """
    targets = np.zeros(len(active_symbols))
    sel_set = set(sel_idx)
    use_mtm = current_prices is not None and pv is not None

    for i, sym in enumerate(active_symbols):
        if i not in sel_set:
            continue

        if use_mtm:
            assert current_prices is not None
            assert pv is not None
            shares = state.shares.get(sym, 0)
            price = max(float(current_prices[i]), 1e-6)
            pre_decay_weight = (shares * price) / max(float(pv), 1.0)
        else:
            pre_decay_weight = float(state.weights.get(sym, 0.0))

        pre_decay_weight = min(max(pre_decay_weight, 0.0), cfg.MAX_SINGLE_NAME_WEIGHT)
        targets[i] = pre_decay_weight * cfg.DECAY_FACTOR

    return targets


_LAZY_OPTIMIZER_EXPORTS = frozenset({
    "InstitutionalRiskEngine",
    "SolverDiagnostics",
    "_ConstraintBuilder",
    "raw_rets_empty_after_sanitization",
    "_validate_optimizer_input_shapes",
    "_apply_history_gate",
    "_fill_missing_returns",
    "_drop_zero_volatility_columns",
    "_compute_exposure_bounds",
})


def __getattr__(name: str) -> Any:
    """Lazily re-export optimizer symbols.

    Delays loading the optimizer module until an optimizer symbol is actually
    used, so ``import momentum_engine`` avoids importing it eagerly.
    """
    if name in _LAZY_OPTIMIZER_EXPORTS:
        import momentum_optimizer

        value = getattr(momentum_optimizer, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals()) | _LAZY_OPTIMIZER_EXPORTS)
