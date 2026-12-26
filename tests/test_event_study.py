"""Temporal boundaries and controls for the opt-in Pivot study."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from predixlab_signals.model.walkforward import Fold, make_folds
from predixlab_signals.research.candidates import (
    BREAK_FAILURE,
    GAP_ACCEPTANCE,
    STRESS_RESISTANCE,
    confirmation_candidates,
    event_setups,
    price_context,
    range_surge,
    turn_features,
)
from predixlab_signals.research.replay import (
    KEY,
    SPLIT,
    check_gaps,
    eligible_dataset,
    resolved_pivots,
)
from predixlab_signals.research.study import (
    _cohort,
    _matched_calls,
    forward_outcomes,
    match_delays,
    pair_range_alerts,
    paired_sensitivity,
    range_outcomes,
    turn_support,
)
from predixlab_signals.signals.models.pivot import BUY_TURN, NO_TURN, SELL_TURN


def _bars(n: int, names: int = 1) -> pd.DataFrame:
    return pd.DataFrame({
        "date": np.tile(pd.bdate_range("2020-01-01", periods=n), names),
        "symbol": np.repeat([f"S{i:03d}" for i in range(names)], n),
        "session": np.tile(np.arange(n), names),
        "open": 100.0, "close": 100.0, "high": 101.0, "low": 99.0,
        "volume": 100.0, "atr_pct_label": 0.01, "event": NO_TURN,
        "pivot_low_score": 0.2, "pivot_high_score": 0.1,
    })


def test_eligibility_uses_prior_prices_not_future_length_or_label_availability():
    raw = _bars(420, 3)
    calendar = pd.DatetimeIndex(raw["date"].unique())
    raw["is_member"] = raw["session"].ge(400) | raw["symbol"].eq("S002")
    raw = raw.drop(index=405)
    raw = raw[~(raw["symbol"].eq("S002") & raw["session"].ge(399))]
    data = raw[KEY].assign(pivot=0.0, y_swing_pos=0.1, y_edge=0.2, fwd_ret=0.3)
    data.loc[data["symbol"] == "S000", "y_swing_pos"] = 0.9
    frame = eligible_dataset(data, raw, calendar)
    # The gap censors the targets, not the otherwise eligible pre-gap calls.
    gapped = frame[frame["symbol"] == "S000"]
    assert gapped["date"].tolist() == list(calendar[400:405])
    assert gapped["y_swing_pos"].isna().all()
    other = frame[frame["symbol"] == "S001"]
    assert len(other) == 20 and not frame["symbol"].eq("S002").any()
    assert other["y_swing_pos_cs"].iloc[:10].eq(0).all()
    assert other["y_barrier_cs"].iloc[-10:].isna().all()


def test_long_calendar_gap_does_not_guarantee_a_trading_session_embargo():
    daily = pd.bdate_range("2013-01-01", "2026-11-27")
    folds = make_folds(pd.Series(daily), **SPLIT)
    check_gaps(folds, daily)
    gap = (daily > folds[0].valid_end) & (daily < folds[0].test_start)
    with pytest.raises(ValueError, match="trading-session embargo"):
        check_gaps(folds, daily[~gap])


def test_zigzag_cannot_supervise_a_fit_until_the_leg_actually_confirms():
    bars = _bars(450)
    close = np.r_[np.full(400, 100.0), 110, np.full(36, 90.0), np.full(13, 120.0)]
    bars = bars.assign(high=close + 0.5, low=close - 0.5, close=close)
    dates = pd.DatetimeIndex(bars["date"])
    fold = Fold(3, dates[0], dates[200], dates[230], dates[300], dates[398], dates[440])
    before = resolved_pivots(bars, [fold], dates)
    assert before.loc[400] == 1 and before.loc[401:].isna().all()
    # The rally on session 437 falls in the excluded last five sessions.
    pd.testing.assert_series_equal(
        before.iloc[:436], resolved_pivots(bars.iloc[:436], [fold], dates)
    )
    later = resolved_pivots(bars, [replace(fold, test_end=dates[-1])], dates)
    assert later.loc[401] == -1


def test_turn_support_requires_the_entire_window_inside_the_resolved_fold():
    f = pd.DataFrame({"run": 1, "ready": True}, index=range(18))
    panel = pd.DataFrame({"fold": [4] * 9 + [5] * 9, "truth": 0.0})
    panel.loc[16:, "truth"] = np.nan
    assert np.flatnonzero(turn_support(f, panel)).tolist() == [3, 4, 5, 12]


def test_turn_match_is_one_to_one_and_preserves_early_and_late_signs():
    delays = match_delays(np.array([3, 6, 7, 12, 16]), np.array([0, 4, 15]))
    np.testing.assert_equal(delays, [3.0, 2.0, np.nan, -3.0, np.nan])


def test_paired_blocks_credit_the_same_extrema_across_signal_dates_and_symbols():
    block = pd.DataFrame({
        "symbol": ["A"] * 4 + ["B"] * 4,
        "session": [0, 1, 19, 22] * 2,
        "extreme": [True, False, True, False] * 2,
        "baseline": [False, True, False, True] * 2,
        "reselect": [True, False, True, False] * 2,
    })
    matches = {name: _matched_calls(block, name) for name in ("baseline", "reselect")}
    result = paired_sensitivity(block, matches, pd.Index(range(40)))
    assert result["newly_covered"] == result["lost_coverage"] == 0
    assert result["precision_delta_95"] == result["recall_delta_95"] == [0, 0]


def test_confirmation_cutoff_and_scaler_ignore_future_features():
    x = pd.DataFrame({
        "confirmed": [True, False, True, False, False, True, False],
        "fresh": [True, True, False, True, False, False, True],
        "recovery": [2.0, 0.5, 0.2, 1.0, 0.1, 1.0, 0.5],
    })
    y = pd.Series([True, False, False, True])
    prefix, cutoff = confirmation_candidates(x.iloc[:6], y)
    x.loc[6, "recovery"] = 10000
    full, extended_cutoff = confirmation_candidates(x, y)
    assert cutoff == extended_cutoff
    pd.testing.assert_frame_equal(full.iloc[:6], prefix)
    assert full.loc[x["confirmed"], "add_only"].all()
    assert full.loc[y.index, "reselect"].sum() == 2


def test_new_alerts_use_only_completed_sessions_and_uncontaminated_volume():
    bars = _bars(75, 100)
    ohlcv = ["open", "high", "low", "close", "volume"]
    bars.loc[59, ohlcv] = [100, 103, 99, 102, 100]
    bars.loc[60, ohlcv] = [102, 104.5, 101, 104, 100]
    bars.loc[75 + 60, ohlcv] = [101, 103, 100.5, 102.8, 150]
    bars.loc[[75 + 65, 75 + 71], ohlcv] = [101, 103, 100.5, 102.8, 200]
    bars.loc[150 + 59, ohlcv] = [100, 103, 99, 102, 100]
    bars.loc[150 + 60, ohlcv] = [102, 103, 99.6, 100, 100]
    bars.loc[225 + 60, ohlcv] = [101, 103, 100.5, 102.8, 149]
    f = price_context(bars)
    events = event_setups(f, bars["event"])
    assert events[STRESS_RESISTANCE][0].loc[60]
    assert events[GAP_ACCEPTANCE][0].loc[[135, 140, 146]].tolist() == [True, False, True]
    assert events[GAP_ACCEPTANCE][1].loc[285]
    assert not events[GAP_ACCEPTANCE][1].loc[140]
    assert events[BREAK_FAILURE][0].loc[[209, 210]].tolist() == [False, True]
    prefix = bars[bars["session"] <= 60]
    context = price_context(prefix)
    for event, (trigger, peer) in event_setups(context, prefix["event"]).items():
        pd.testing.assert_series_equal(trigger, events[event][0].loc[prefix.index])
        assert not (trigger & peer).any()
    for side in (BUY_TURN, SELL_TURN):
        pd.testing.assert_frame_equal(
            turn_features(f, bars, side).loc[prefix.index], turn_features(context, prefix, side)
        )


def test_next_open_costs_full_loss_window_and_censoring():
    bars = _bars(24)
    bars.loc[0, "low"] = 1.0
    bars.loc[1, "open"] = 80.0
    bars.loc[10, ["low", "close"]] = [76.0, 90.0]
    f = price_context(bars)
    fold = pd.Series([4] * 12 + [5] * 12)
    out = forward_outcomes(f, fold)
    assert out.loc[0, "net"] == pytest.approx(90 / 80 - 1 - 0.002)
    assert out.loc[0, "loss_5pct"] == 1
    assert out.loc[2:11, "net"].isna().all()
    gapped = price_context(bars.drop(index=17))
    assert forward_outcomes(gapped, fold).loc[12:, "net"].isna().all()


def test_controls_use_only_completed_same_day_peers_not_unmatched_dates():
    outcomes = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-01"] * 3 + ["2024-01-02", "2024-01-03"]),
        "net": [0.1, -0.1, 0.0, 0.9, np.nan], "loss_5pct": [1, 0, 0, 0, np.nan],
    })
    selected = pd.Series([True, False, False, True, True])
    result = _cohort(outcomes, selected, ~selected, "net")
    assert (result["fired"], result["complete"], result["paired"]) == (3, 2, 1)
    assert result["primary_delta"] == pytest.approx(0.15)


def test_range_alert_needs_ten_quiet_days_after_a_full_prior_history():
    level = pd.Series(0.02, index=range(160))
    level.loc[[130, 131, 141, 152]] = 0.05
    run = pd.Series(1, index=level.index)
    alerts = range_surge(level, run)
    assert np.flatnonzero(alerts).tolist() == [130, 152]
    pd.testing.assert_series_equal(alerts.iloc[:140], range_surge(level.iloc[:140], run.iloc[:140]))


def test_range_measurement_excludes_today_and_requires_large_and_unusual():
    bars = _bars(150).assign(high=104.0, low=96.0, run=1)
    bars.loc[130, "high"] = 200
    bars.loc[135, "high"] = 106
    fold = pd.Series(6, index=bars.index)
    out = range_outcomes(bars, fold)
    assert out.loc[130, "typical"] == pytest.approx(0.08)
    assert out.loc[130, "big"] == 1 and out.loc[130, "hit"] == 0
    bars.loc[140, "high"] = 109
    assert range_outcomes(bars, fold).loc[130, "hit"] == 1
    fold.loc[140:] = 7
    assert pd.isna(range_outcomes(bars, fold).loc[130, "hit"])


def test_range_pairs_are_exclusive_same_day_and_do_not_reuse_controls():
    alerts = pd.DataFrame({
        "symbol": list("ABCDEFG"), "date": [1, 1, 1, 1, 1, 1, 2],
        "atr_pct": [0.01, 0.02, 0.021, 0.019, 0.03, 0.04, 0.04],
        "model": [True, True, True, False, True, True, False],
        "atr": [False, False, False, True, True, False, True],
    })
    assert pair_range_alerts(alerts).values.tolist() == [[1, 3]]
