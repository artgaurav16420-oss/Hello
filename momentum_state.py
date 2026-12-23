"""
momentum_state.py — Mutable portfolio state and JSON serialization.

Tracks cash, holdings, risk-control flags, and persistence helpers for the
live trading and backtest engines.  Kept free of optimizer/solver imports so
state loading never pulls the OSQP/scipy stack.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from momentum_config import (
    DEFAULT_MAX_ABSENT_PERIODS,
    UltimateConfig,
    absent_symbol_effective_price,
    get_adaptive_cvar_min_obs,
)

logger = logging.getLogger("momentum_engine.state")


@dataclass
class PortfolioState:
    """
    Representation of the current live state of the trading portfolio.
    Tracks cash, shares, trade history, and risk control parameters.
    """
    RISK_CONTROL_FIELDS: ClassVar[Tuple[str, ...]] = (
        "override_active",
        "override_cooldown",
        "consecutive_failures",
        "decay_rounds",
    )
    weights:              Dict[str, float] = field(default_factory=dict)
    shares:               Dict[str, int]   = field(default_factory=dict)
    entry_prices:         Dict[str, float] = field(default_factory=dict)
    equity_hist:          List[float]      = field(default_factory=list)
    universe:             List[str]        = field(default_factory=list)
    cash:                 float            = 1_000_000.0
    exposure_multiplier:  float            = 1.0
    override_active:      bool             = False
    override_cooldown:    int              = 0
    consecutive_failures: int              = 0
    # Presence-aware optional fields: None means "missing from persisted state",
    # allowing callers to apply UltimateConfig defaults only when absent.
    equity_hist_cap:      Optional[int]    = None
    max_absent_periods:   Optional[int]    = None
    absent_periods:       Dict[str, int]   = field(default_factory=dict)
    last_known_prices:    Dict[str, float] = field(default_factory=dict)
    last_known_volatility: Dict[str, float] = field(default_factory=dict)
    vol_hist:             Dict[str, deque] = field(default_factory=dict)
    decay_rounds:         int              = 0
    dividend_ledger:      Dict[str, str]   = field(default_factory=dict)
    last_rebalance_date:  str              = ""

    def __post_init__(self) -> None:
        """Initialize transient private state and default caps after dataclass instantiation."""
        self._initial_cash = float(self.cash)
        self._initial_exposure_multiplier = float(self.exposure_multiplier)
        if self.equity_hist_cap is None:
            self._equity_hist_cap = max(500, int(UltimateConfig().CVAR_LOOKBACK * 2))
        else:
            self._equity_hist_cap = int(self.equity_hist_cap)

    def update_exposure(
        self,
        regime_score:   float,
        realized_cvar:  float,
        cfg:            UltimateConfig,
        gross_exposure: float = 1.0,
    ) -> None:
        """
        Dynamically adjust the portfolio's exposure multiplier based on regime and risk.
        Implements a sigmoid regime response and an immediate override (halving) if CVaR limits are breached.

        Args:
            regime_score (float): Probability of a favorable market regime [0, 1].
            realized_cvar (float): The current portfolio's realized Conditional Value-at-Risk.
            cfg (UltimateConfig): Configuration for risk limits and deleveraging speeds.
            gross_exposure (float): Current total proportional exposure (sum of |weights|).
        """
        target   = 1.0 / (1.0 + np.exp(-cfg.REGIME_SIGMOID_STEEPNESS * (regime_score - 0.5)))
        new_mult = self.exposure_multiplier + float(
            np.clip(target - self.exposure_multiplier, -cfg.DELEVERAGING_LIMIT, cfg.DELEVERAGING_LIMIT)
        )

        normalised_cvar = realized_cvar / max(float(gross_exposure), 0.05)
        # Align breach detection with the daily ceiling used by the risk engine.
        risk_threshold = max(cfg.CVAR_DAILY_LIMIT, cfg.MAX_PORTFOLIO_RISK_PCT)
        if cfg.CVAR_DAILY_LIMIT > 0:
            risk_threshold = cfg.CVAR_DAILY_LIMIT
        breach = normalised_cvar > risk_threshold

        if gross_exposure < 0.01:
            self.exposure_multiplier = float(
                np.clip(new_mult, cfg.MIN_EXPOSURE_FLOOR, 1.0)
            )
            # Only decrement cooldown if there is no ongoing risk breach.
            if self.override_cooldown > 0 and not breach:
                self.override_cooldown -= 1
            if self.override_cooldown == 0 and self.override_active:
                self.override_active = False
            return

        # Decrement cooldown, but evaluate the breach condition after clearing
        # override_active so a sustained breach spanning the entire cooldown
        # period re-arms the override immediately on the step cooldown reaches
        # zero, rather than allowing one unprotected rebalance.
        # Save the original cooldown before decrementing so the re-arm max()
        # below preserves a longer externally-set cooldown.  Without the saved
        # value override_cooldown is already 0 at the max() call.
        original_cooldown = self.override_cooldown
        if self.override_cooldown > 0:
            self.override_cooldown -= 1

        # Clear override once cooldown has fully expired.
        if self.override_cooldown == 0 and self.override_active:
            self.override_active = False

        # Re-check breach after override is cleared.  If cooldown just expired
        # AND we are still in breach, re-arm immediately (no free step).
        if breach and not self.override_active and self.override_cooldown == 0:
            # When already at MIN_EXPOSURE_FLOOR, cap the override multiplier at
            # the floor so the subsequent clip keeps the intent explicit.
            halved = self.exposure_multiplier * 0.5
            override_mult            = max(cfg.MIN_EXPOSURE_FLOOR, halved)
            self.exposure_multiplier = min(new_mult, override_mult)
            self.override_active     = True
            self.override_cooldown   = max(original_cooldown, 4)
        else:
            self.exposure_multiplier = new_mult

        self.exposure_multiplier = float(
            np.clip(self.exposure_multiplier, cfg.MIN_EXPOSURE_FLOOR, 1.0)
        )

    def realised_cvar(self, min_obs: int = 30, cfg: Optional["UltimateConfig"] = None) -> float:
        """Return realised portfolio CVaR from recent equity history.

        CVaR is computed over a rolling window capped at `equity_hist_cap` bars.
        History older than this cap is discarded.
        """
        if cfg is not None:
            min_obs = get_adaptive_cvar_min_obs(cfg)

        n = len(self.equity_hist)
        if n < min_obs:
            if n > 1:
                logger.debug(
                    "CVaR computed on only %d observations (min %d for stability); "
                    "returning 0.0 during warm-up.", n, min_obs,
                )
            return 0.0

        rets  = np.log1p(
            pd.Series(self.equity_hist).pct_change(fill_method=None).clip(lower=-0.99)
        ).dropna()
        if rets.empty:
            return 0.0
        var_q = rets.quantile(0.05)
        tail  = rets[rets <= var_q]
        return round(max(0.0, -float(tail.mean())), 10) if not tail.empty else 0.0

    def record_eod(self, prices: Dict[str, float]) -> None:
        """
        Update the portfolio's equity history at the end of a trading session.
        Calculates Net Asset Value (NAV) using current prices and handles missing data.

        Args:
            prices (Dict[str, float]): Map of symbol to current closing price.
        """
        max_absent_periods = (
            self.max_absent_periods
            if self.max_absent_periods is not None
            else DEFAULT_MAX_ABSENT_PERIODS
        )
        pv = self.cash
        for sym, n_shares in self.shares.items():
            px = prices.get(sym)
            if px is not None:
                px = float(px)
                self.last_known_prices[sym] = px
            else:
                last_px = self.last_known_prices.get(sym)
                if last_px is None:
                    logger.warning(
                        "record_eod: no price for %s and no last known price; treating as ₹0.", sym
                    )
                    px = 0.0
                else:
                    absent_n = int(self.absent_periods.get(sym, 0))
                    px = absent_symbol_effective_price(last_px, absent_n, max_absent_periods)
            pv += n_shares * float(px or 0.0)

        pv_rounded = round(float(pv), 10)
        self.equity_hist.append(pv_rounded)
        if self.equity_hist_cap is None:
            self._equity_hist_cap = max(500, int(UltimateConfig().CVAR_LOOKBACK * 2))
        else:
            self._equity_hist_cap = int(self.equity_hist_cap)
        if self._equity_hist_cap > 0 and len(self.equity_hist) > self._equity_hist_cap:
            self.equity_hist = self.equity_hist[-self._equity_hist_cap:]

    def record_volatility(self, current_date: pd.Timestamp, vol_by_symbol: Dict[str, float], cap: int) -> None:
        """Record realized volatility for symbols to be used in CVaR estimates."""
        effective_cap = int(cap)
        for sym, vol in vol_by_symbol.items():
            vol_value = float(vol)
            self.last_known_volatility[sym] = vol_value
            hist = self.vol_hist.get(sym)
            if hist is None:
                hist = deque(maxlen=effective_cap)
                self.vol_hist[sym] = hist
            elif hist.maxlen != effective_cap:
                hist = deque(hist, maxlen=effective_cap)
                self.vol_hist[sym] = hist
            hist.append((pd.Timestamp(current_date), vol_value))

    def reset(self) -> None:
        """Clear all holdings and history, resetting capital to the initial balance."""
        initial_cash = float(getattr(self, "_initial_cash", self.cash))
        self.shares = {}
        self.cash = initial_cash
        self.equity_hist = []
        self.weights = {}
        self.entry_prices = {}
        self.last_known_prices = {}
        self.last_known_volatility = {}
        self.vol_hist = {}
        self.absent_periods = {}
        self.exposure_multiplier = float(getattr(self, "_initial_exposure_multiplier", 1.0))
        self.override_active = False
        self.override_cooldown = 0
        self.consecutive_failures = 0
        self.decay_rounds = 0

    def to_dict(self) -> dict:
        """Serialize the entire portfolio state into a primitive dictionary for storage."""
        def _r(v):
            """Recursively round float values for stable JSON serialization.

            Args:
                v: Arbitrary nested value from portfolio state.

            Returns:
                Any: Value with floats rounded and mappings/lists normalized.

            Raises:
                Exception: Propagates unexpected recursion/type errors.
            """
            if isinstance(v, float):
                return round(v, 10)
            if isinstance(v, dict):
                return {k: _r(val) for k, val in sorted(v.items())}
            if isinstance(v, list):
                return [_r(x) for x in v]
            return v
        return {
            "weights":              _r(self.weights),
            "shares":               dict(sorted(self.shares.items())),
            "entry_prices":         _r(self.entry_prices),
            "equity_hist":          _r(self.equity_hist),
            "universe":             sorted(self.universe),
            "cash":                 _r(self.cash),
            "exposure_multiplier":  _r(self.exposure_multiplier),
            "override_active":      self.override_active,
            "override_cooldown":    self.override_cooldown,
            "consecutive_failures": self.consecutive_failures,
            "equity_hist_cap":      self.equity_hist_cap,
            "max_absent_periods":   self.max_absent_periods,
            "absent_periods":       dict(sorted(self.absent_periods.items())),
            "last_known_prices":    _r(self.last_known_prices),
            "last_known_volatility": _r(self.last_known_volatility),
            "vol_hist":             {
                k: {
                    "maxlen": vals.maxlen,
                    "data": [(pd.Timestamp(d).replace(tzinfo=None).isoformat(), float(v)) for d, v in vals],
                }
                for k, vals in sorted(self.vol_hist.items())
            },
            "decay_rounds":         self.decay_rounds,
            "dividend_ledger":      dict(sorted(self.dividend_ledger.items())),
            "last_rebalance_date":  self.last_rebalance_date,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PortfolioState":
        """
        Deserialize and restore a PortfolioState from a dictionary.
        Performs type validation and applies defaults for missing fields.
        """
        ps = cls()
        errors: List[str] = []
        risk_errors: List[str] = []

        def fetch(key: str, coercer: Any, default: Any) -> Any:
            return _deserialize_field(
                d, key, coercer, default, cls.RISK_CONTROL_FIELDS, errors, risk_errors
            )

        ps.weights = fetch("weights", _to_float_dict, {})
        ps.shares = fetch("shares", _to_int_dict, {})
        ps.entry_prices = fetch("entry_prices", _to_float_dict, {})
        ps.equity_hist = fetch("equity_hist", _to_float_list, [])
        ps.universe = fetch("universe", list, [])
        ps.cash = fetch("cash", float, ps.cash)
        ps.exposure_multiplier = fetch("exposure_multiplier", float, 1.0)
        ps.override_active = fetch("override_active", _as_bool_flag, False)
        ps.override_cooldown = fetch("override_cooldown", _as_nonneg_int, 0)
        ps.consecutive_failures = fetch("consecutive_failures", _as_nonneg_int, 0)
        ps.equity_hist_cap = _load_equity_hist_cap(d)
        ps.max_absent_periods = fetch("max_absent_periods", _as_optional_nonneg_int, None)
        ps.absent_periods = fetch("absent_periods", _to_int_dict, {})
        ps.last_known_prices = fetch("last_known_prices", _to_float_dict, {})
        ps.last_known_volatility = fetch("last_known_volatility", _to_float_dict, {})
        ps.vol_hist = fetch("vol_hist", _deserialize_vol_hist, {})
        ps.decay_rounds = fetch("decay_rounds", _as_nonneg_int, 0)
        ps.dividend_ledger = fetch("dividend_ledger", _to_str_dict, {})
        ps.last_rebalance_date = fetch("last_rebalance_date", str, "")
        ps._initial_cash = float(ps.cash)
        ps._initial_exposure_multiplier = float(ps.exposure_multiplier)
        if ps.equity_hist_cap is None:
            ps._equity_hist_cap = max(500, int(UltimateConfig().CVAR_LOOKBACK * 2))
        else:
            ps._equity_hist_cap = int(ps.equity_hist_cap)
        if ps._equity_hist_cap > 0 and len(ps.equity_hist) > ps._equity_hist_cap:
            ps.equity_hist = ps.equity_hist[-ps._equity_hist_cap:]

        if errors:
            logger.error(
                "PortfolioState.from_dict: %d field(s) reset to defaults: %s", len(errors), errors
            )
        if risk_errors:
            logger.critical(
                "PortfolioState.from_dict: %d risk-control field(s) reset to defaults: %s",
                len(risk_errors),
                risk_errors,
            )
        return ps


def _as_bool_flag(value: Any) -> bool:
    """Safely cast various input types (str, int) to a boolean flag."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"true", "1", "yes", "y", "on"}:
            return True
        if v in {"false", "0", "no", "n", "off"}:
            return False
        raise ValueError(f"cannot parse bool from '{value}'")
    if isinstance(value, int):
        if value in (0, 1):
            return bool(value)
        raise ValueError(f"integer bool flag must be 0/1, got {value}")
    raise TypeError(f"unsupported bool type: {type(value).__name__}")


def _as_nonneg_int(value: Any) -> int:
    """Parse a non-negative integer, raising ValueError if negative or unparseable."""
    parsed = int(value)
    if parsed < 0:
        raise ValueError(f"value must be non-negative, got {parsed}")
    return parsed


def _as_optional_nonneg_int(value: Any) -> Optional[int]:
    """Parse an optional non-negative integer (handles None)."""
    if value is None:
        return None
    return _as_nonneg_int(value)


def _to_float_dict(v: Any) -> Dict[str, float]:
    """Coerce a dictionary to {str: float}."""
    return {str(k): float(x) for k, x in v.items()}


def _to_int_dict(v: Any) -> Dict[str, int]:
    """Coerce a dictionary to {str: int}."""
    return {str(k): int(x) for k, x in v.items()}


def _to_str_dict(v: Any) -> Dict[str, str]:
    """Coerce a dictionary to {str: str}."""
    return {str(k): str(x) for k, x in v.items()}


def _to_float_list(v: Any) -> List[float]:
    """Coerce an iterable to [float]."""
    return [float(x) for x in v]


def _load_equity_hist_cap(payload: dict) -> Optional[int]:
    """Helper to extract and validate the history cap from a state payload."""
    if "equity_hist_cap" not in payload:
        return None
    value = payload.get("equity_hist_cap")
    if value is None:
        return None
    try:
        return _as_optional_nonneg_int(value)
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        logger.warning(
            "PortfolioState.from_dict: invalid non-critical field 'equity_hist_cap' (%s); using None.",
            exc,
        )
        return None


def _deserialize_vol_hist(value: Any) -> Dict[str, deque]:
    """Deserialize volatility history deques from a list-based representation."""
    default_maxlen = max(500, int(UltimateConfig().CVAR_LOOKBACK * 2))
    out: Dict[str, deque] = {}
    for k, vals in value.items():
        try:
            rows = vals.get("data", []) if isinstance(vals, dict) else vals
            maxlen_raw = vals.get("maxlen", default_maxlen) if isinstance(vals, dict) else default_maxlen
            maxlen = int(maxlen_raw) if maxlen_raw is not None else default_maxlen
            out[str(k)] = deque(
                ((pd.Timestamp(d), float(vol)) for d, vol in rows),
                maxlen=maxlen,
            )
        except (TypeError, ValueError, KeyError, IndexError) as exc:
            logger.warning(
                "PortfolioState.from_dict: skipping malformed vol_hist entry for %s (%s)",
                k,
                exc,
            )
    return out


def _deserialize_field(
    payload: dict,
    key: str,
    converter: Any,
    default: Any,
    risk_control_fields: Tuple[str, ...] = (),
    errors: Optional[List[str]] = None,
    risk_control_errors: Optional[List[str]] = None,
) -> Any:
    """
    Robust field extractor for state dictionary.
    Tracks whether errors occurred in sensitive risk-control fields.
    """
    try:
        if key not in payload:
            return default
        return converter(payload[key])
    except Exception as exc:
        # Broad catch is intentional: converter is caller-provided and may raise
        # arbitrary exception types depending on the target field.
        logger.warning(
            "PortfolioState.from_dict: field '%s' failed conversion (%s); using default.",
            key,
            exc,
        )
        if errors is not None or risk_control_errors is not None:
            msg = f"{key}: {exc}"
            if key in risk_control_fields and risk_control_errors is not None:
                risk_control_errors.append(msg)
            elif errors is not None:
                errors.append(msg)
        return default
