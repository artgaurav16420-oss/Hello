"""
momentum_slippage.py — Shared transaction-cost (slippage) calculations.

Both the optimizer turnover penalty and execution-time trade sizing use the
same one-way slippage model: a flat commission floor plus capped quadratic
market impact based on trade notional relative to average daily volume.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np

from momentum_config import UltimateConfig


def compute_one_way_slip_rate(
    cfg: UltimateConfig,
    portfolio_value: float,
    adv_notional: Optional[float],
    trade_notional: Optional[float] = None,
) -> float:
    """
    Compute per-name one-way slippage rate including flat commission and market impact.
    """
    if adv_notional is None or not np.isfinite(adv_notional) or adv_notional <= 0:
        return cfg.ROUND_TRIP_SLIPPAGE_BPS / 20_000.0
    trade_value = (
        trade_notional
        if (trade_notional is not None and np.isfinite(trade_notional) and trade_notional > 0)
        else portfolio_value
    )
    return float(_compute_one_way_slip_rate_from_trade_value(cfg, float(adv_notional), float(trade_value)))


def _compute_one_way_slip_rate_from_trade_value(
    cfg: UltimateConfig,
    adv_notional: Union[float, np.ndarray],
    trade_value: Union[float, np.ndarray],
) -> Union[float, np.ndarray]:
    """Compute one-way slippage rate from already-resolved trade notional(s)."""
    base_rate = cfg.ROUND_TRIP_SLIPPAGE_BPS / 20_000.0
    adv_arr = np.asarray(adv_notional, dtype=float)
    trade_arr = np.asarray(trade_value, dtype=float)
    valid_adv = np.isfinite(adv_arr) & (adv_arr > 0)
    impact = np.zeros_like(trade_arr, dtype=float)
    np.divide(cfg.IMPACT_COEFF * trade_arr, adv_arr, out=impact, where=valid_adv)
    impact = np.clip(impact, 0.0, 0.05)
    rates = np.where(valid_adv, np.maximum(base_rate, impact), base_rate)
    if np.ndim(rates) == 0:
        return float(rates)
    return rates


def _resolve_trade_notional(
    portfolio_value: float,
    trade_notional: Optional[Union[float, np.ndarray]],
) -> Union[float, np.ndarray]:
    """Return provided trade notional when valid/positive, otherwise fall back to portfolio value."""
    if trade_notional is None:
        return float(portfolio_value)
    trade_arr = np.asarray(trade_notional, dtype=float)
    resolved = np.where(np.isfinite(trade_arr) & (trade_arr > 0), trade_arr, float(portfolio_value))
    if np.ndim(resolved) == 0:
        return float(resolved)
    return resolved


def _compute_one_way_slip_rate_vectorized(
    cfg: UltimateConfig,
    portfolio_value: float,
    adv_notional: np.ndarray,
    trade_notional: np.ndarray,
) -> np.ndarray:
    """
    Vectorized version of slippage calculation for bulk optimization constraints.

    Args:
        cfg (UltimateConfig): Configuration for slippage parameters.
        portfolio_value (float): Total portfolio value.
        adv_notional (np.ndarray): Matrix/array of symbol ADV values.
        trade_notional (np.ndarray): Matrix/array of intended trade sizes.

    Returns:
        np.ndarray: Matrix of calculated one-way slippage rates.
    """
    trade_values = _resolve_trade_notional(portfolio_value, trade_notional)
    res = _compute_one_way_slip_rate_from_trade_value(cfg, adv_notional, trade_values)
    return np.asarray(res, dtype=float)
