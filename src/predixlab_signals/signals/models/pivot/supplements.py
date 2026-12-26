"""Local-low price confirmation and delayed-high monitoring after original Pivot rules."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from predixlab_signals.signals.models.pivot.common import (
    _atr,
    _conviction,
    _range_position,
    _sequence_additions,
)
from predixlab_signals.signals.models.pivot.config import TurningPointConfig
from predixlab_signals.signals.models.pivot.events import BOTTOM_TURN, BUY_TURN, NO_TURN

MIN_SCORED_SESSIONS = 60
MAX_ANCHOR_AGE = 3


def _reversal_ages(
    extreme: np.ndarray,
    start: np.ndarray,
    close: np.ndarray,
    prior_atr: np.ndarray,
    proof: np.ndarray,
    *,
    bottom: bool,
) -> np.ndarray:
    """Return the active anchor's age at its first qualifying close, zero elsewhere."""
    ages = np.zeros(len(close), dtype=np.intp)
    anchor: int | None = None
    for i in range(len(close)):
        if anchor is not None:
            replaced = extreme[i] <= extreme[anchor] if bottom else extreme[i] >= extreme[anchor]
            if replaced or i - anchor > MAX_ANCHOR_AGE:
                anchor = None
        if start[i]:
            anchor = i
            continue
        if anchor is None or i + 1 < MIN_SCORED_SESSIONS or not proof[i]:
            continue
        move = close[i] - extreme[anchor] if bottom else extreme[anchor] - close[i]
        if move / prior_atr[anchor] >= (2.0 if bottom else 1.0):
            ages[i] = i - anchor
            anchor = None
    return ages


def _proposals(
    group: pd.DataFrame,
    atr: np.ndarray,
    high_conviction: np.ndarray | None,
    cfg: TurningPointConfig,
) -> tuple[np.ndarray, np.ndarray]:
    low = group["low"].to_numpy(dtype=float)
    high = group["high"].to_numpy(dtype=float)
    close = group["close"].to_numpy(dtype=float)
    prior_atr = np.r_[np.nan, atr[:-1]]
    valid = np.isfinite(prior_atr) & (prior_atr > 0)

    previous_high = group["high"].shift().rolling(10).max().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = (previous_high - low) / prior_atr
        location = (close - low) / (high - low)
        bar_range = (high - low) / atr
    start = (
        valid
        & (low < group["low"].shift().rolling(4).min().to_numpy())
        & (depth >= 3.0)
    )
    proof = (
        np.r_[False, close[1:] > high[:-1]]
        & (high > low)
        & (location >= 0.65)
        & (close <= high)
    )
    bottom_age = _reversal_ages(low, start, close, prior_atr, proof, bottom=True)

    top = np.zeros(len(group), dtype=bool)
    if high_conviction is not None:
        evidence = np.isfinite(group["_p_pivot_high_q"].to_numpy(dtype=float))
        pos = _range_position(group, 20, 10)
        context = _range_position(group, 60, 20)
        start = (
            valid
            & evidence
            & (high > group["high"].shift().rolling(4).max().to_numpy())
            & (pos >= cfg.peak_pct)
            & (context >= cfg.context_sell_bound)
            & ~high_conviction
        )
        proof = np.r_[False, close[1:] < low[:-1]] & evidence & high_conviction
        if cfg.trigger_pct is not None:
            cap = pos >= 1.0 - cfg.trigger_pct
            if cfg.waiver_uses_bar_range and cfg.reversal_waiver_atr is not None:
                wide = (atr > 0) & (bar_range >= cfg.reversal_waiver_atr)
                cap |= wide & (pos >= 1.0 - cfg.waiver_pct)
            proof &= cap
        top = _reversal_ages(high, start, close, prior_atr, proof, bottom=False) > 0
    return bottom_age, top


def _sequence_supplements(
    existing: np.ndarray,
    bottom: np.ndarray,
    top: np.ndarray,
    close: np.ndarray,
    atr: np.ndarray,
    cfg: TurningPointConfig,
) -> tuple[np.ndarray, np.ndarray]:
    return _sequence_additions(
        existing, bottom, top, close, atr,
        cfg.refractory, cfg.rearm_atr, cfg.rearm_uses_path, cfg.rearm_max_bars,
        preserve_future_events=False,
    )


def _price_confirmations(
    existing: np.ndarray,
    ages: np.ndarray,
    close: np.ndarray,
    atr: np.ndarray,
    cfg: TurningPointConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Test each proof against prior events, omitting only its own low detections."""
    confirmed = np.zeros(len(existing), dtype=bool)
    followups = np.zeros(len(existing), dtype=bool)
    history = existing.copy()
    # Older events cannot affect either the gap or rearm after both expire.
    lookback = (
        len(history) if cfg.rearm_max_bars is None
        else max(cfg.refractory, cfg.rearm_max_bars, MAX_ANCHOR_AGE)
    )
    for i in np.flatnonzero(ages):
        if existing[i] not in (NO_TURN, BOTTOM_TURN):
            continue
        window = slice(max(0, i - lookback), i + 1)
        prior = history[window].copy()
        # Keep the reference in history. Only this unbroken anchor's check may
        # look past it, including to an older still-disarmed buy.
        linked = prior[-(ages[i] + 1):]
        own = linked == BOTTOM_TURN
        linked[own] = NO_TURN
        candidate = np.zeros(len(prior), dtype=bool)
        candidate[-1] = True
        kept, _ = _sequence_supplements(
            prior, candidate, np.zeros_like(candidate), close[window], atr[window], cfg,
        )
        if kept[-1]:
            confirmed[i] = True
            followups[i] = existing[i] == NO_TURN and own.any()
            history[i] = BUY_TURN
    return confirmed, followups


@dataclass(kw_only=True)
class PivotSupplements:
    """Opt in for one extraction. Confirm price rebounds and only observe highs.

    Output indexes are pre-cap (symbol, date) keys. In-place confirmations
    keep the original rank and are not additions. Shadow highs never gate lows.
    """

    calendar: pd.DatetimeIndex | None = field(default=None, repr=False)
    additions: pd.MultiIndex | None = field(default=None, init=False)
    followups: pd.MultiIndex | None = field(default=None, init=False)
    shadow_tops: pd.MultiIndex | None = field(default=None, init=False)

    def _sessions(self, frame: pd.DataFrame) -> np.ndarray:
        if self.calendar is not None:
            sessions = self.calendar.sort_values().unique().get_indexer(frame["date"])
            if (sessions < 0).any():
                raise ValueError("Scored panel contains dates outside the trading calendar")
            return sessions
        return frame["date"].rank(method="dense").to_numpy()

    def apply(
        self, frame: pd.DataFrame, existing: np.ndarray, cfg: TurningPointConfig
    ) -> np.ndarray:
        """Read the sorted, calibrated panel after all original events are final."""
        symbols = frame["symbol"].to_numpy()
        split = (symbols[1:] != symbols[:-1]) | (np.diff(self._sessions(frame)) != 1)
        starts = np.r_[0, np.flatnonzero(split) + 1, len(frame)]
        bottoms = np.zeros(len(frame), dtype=bool)
        followups = np.zeros(len(frame), dtype=bool)
        shadow = np.zeros(len(frame), dtype=bool)
        # _conviction falls back to action labels on older bundles. M may not.
        has_heads = cfg.pivot_gate_q is not None and {
            "p_pivot_low", "p_pivot_high", "_p_pivot_low_q", "_p_pivot_high_q",
        } <= set(frame)

        for begin, end in zip(starts[:-1], starts[1:]):
            if end - begin < MIN_SCORED_SESSIONS:
                continue
            run = slice(begin, end)
            bars = frame.iloc[run]
            atr = _atr(bars)
            close = bars["close"].to_numpy(dtype=float)
            high_conviction = _conviction(bars, cfg)[1] if has_heads else None
            ages, high = _proposals(bars, atr, high_conviction, cfg)
            if high.any():
                _, shadow[run] = _sequence_supplements(
                    existing[run], np.zeros_like(high), high, close, atr, cfg,
                )
            if ages.any():
                bottoms[run], followups[run] = _price_confirmations(
                    existing[run], ages, close, atr, cfg,
                )

        keys = ["symbol", "date"]
        added = bottoms & (existing == NO_TURN)
        self.additions = pd.MultiIndex.from_frame(frame.loc[added, keys])
        self.followups = pd.MultiIndex.from_frame(frame.loc[followups, keys])
        self.shadow_tops = pd.MultiIndex.from_frame(frame.loc[shadow, keys])
        result = existing.copy()
        result[bottoms] = BUY_TURN
        return result
