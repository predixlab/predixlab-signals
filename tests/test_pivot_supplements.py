"""Daily price confirmations, high monitoring and publication boundaries."""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from predixlab_signals.config import Paths
from predixlab_signals.jobs import backfill, daily
from predixlab_signals.settings import Settings
from predixlab_signals.signals.models.pivot import (
    BASE_BREAKOUT,
    BOTTOM_TURN,
    BUY_TURN,
    NO_TURN,
    SELL_TURN,
    TOP_TURN,
    TREND_BUY,
    PivotSupplements,
    TurningPointConfig,
)
from predixlab_signals.signals.models.pivot.supplements import (
    _price_confirmations,
    _proposals,
    _reversal_ages,
)
from predixlab_signals.signals.picks import PICK_COLUMNS, select_picks


def _bars(n=62):
    return pd.DataFrame({
        "symbol": "PEER", "date": pd.bdate_range("2025-02-03", periods=n),
        "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0,
        "volume": 1000.0, "score": 0.01, "action": "HOLD",
    })


def _local_low():
    # Exact 3-ATR decline from the oldest eligible high and 2-ATR recovery.
    frame = _bars(60).assign(high=99.0, low=95.0, close=98.0, atr_pct_label=10 / 98)
    frame.loc[46, "low"] = 62.0  # A lower low in the 20-session window.
    frame.loc[48, "high"] = 100.0
    frame.loc[58, ["low", "close", "high", "atr_pct_label"]] = [70, 75, 89, 0.5]
    frame.loc[59, ["low", "close", "high"]] = [77, 90, 97]
    return frame.assign(open=frame["close"])


def test_local_low_uses_pre_anchor_atr_and_can_fire_on_session_60_without_heads():
    frame = _local_low()
    assert select_picks(frame).empty
    assert select_picks(frame.iloc[:-1], supplements=PivotSupplements()).empty
    assert select_picks(frame.iloc[1:], supplements=PivotSupplements()).empty
    event = select_picks(frame, supplements=PivotSupplements()).iloc[0]
    assert event.date == frame.date.iloc[-1]
    assert event.event == event.pivot_event == BUY_TURN
    assert event.actionable and event.kind == "reversal" and event.direction == "long"
    assert event.action == "HOLD" and event.score == frame.score.iloc[-1]


@pytest.mark.parametrize("row,fields,values", [
    (48, ["high"], [99.99]),          # Too shallow.
    (54, ["low"], [70]),              # Not strictly below the previous four.
    (58, ["high"], [90]),             # Equal to, not above, yesterday's high.
    (59, ["high"], [97.1]),           # Just outside the upper 35%.
    (59, ["low", "high"], [90, 90]),  # Flat bar.
    (59, ["low", "close", "high"], [77, 89.9, 96]),
])
def test_local_low_requires_all_price_tests(row, fields, values):
    frame = _local_low()
    frame.loc[row, fields] = values
    assert select_picks(frame, supplements=PivotSupplements()).empty


def _guarded_low(lag=1):
    close = np.r_[np.linspace(145.0, 101.0, 90), 97.5, np.full(lag - 1, 98.5), 99.3]
    frame = _bars(len(close)).assign(
        open=close, close=close, high=close + 0.5, low=close - 0.5, atr_pct_label=1 / close,
    )
    frame.loc[len(close) - 1, "high"] = 99.55
    frame.loc[90, "action"] = "STRONG_BUY"
    return frame


def test_price_confirmation_replaces_only_a_qualified_same_day_detection_in_place():
    frame = _guarded_low()
    original = select_picks(frame)
    assert original.event.tolist() == [BOTTOM_TURN]
    assert not original.actionable.any()
    opt = PivotSupplements()
    confirmed = select_picks(frame, supplements=opt)
    assert confirmed.event.tolist() == confirmed.pivot_event.tolist() == [BUY_TURN]
    assert confirmed.actionable.all() and confirmed.kind.tolist() == ["reversal"]
    fields = ["symbol", "date", "direction", "rank", "action", "score"]
    pd.testing.assert_frame_equal(confirmed[fields], original[fields])
    assert opt.additions.empty
    frame.loc[91, "high"] = 100.0  # Breakout but not a strong close.
    weak = select_picks(frame, supplements=opt)
    assert weak.event.tolist() == [BOTTOM_TURN] and not weak.actionable.any()


@pytest.mark.parametrize("lag", [2, 3, 4])
def test_later_proof_preserves_the_reference_and_stops_after_day_three(lag):
    frame = _guarded_low(lag)
    opt = PivotSupplements()
    prefix = select_picks(frame.iloc[:-1], supplements=opt)
    assert prefix.event.tolist() == [BOTTOM_TURN]
    final = select_picks(frame, supplements=opt)
    pd.testing.assert_frame_equal(final.iloc[:1], prefix)
    if lag == 4:
        assert len(final) == 1 and opt.additions.empty
    else:
        assert final.event.tolist() == [BOTTOM_TURN, BUY_TURN]
        assert final.date.tolist() == [frame.date.iloc[91], frame.date.iloc[-1]]
        assert opt.followups.tolist() == opt.additions.tolist() == [("PEER", frame.date.iloc[-1])]


def test_reference_before_a_replacement_low_still_blocks_the_new_setup():
    frame = _guarded_low(lag=3)
    frame.loc[92, ["low", "high", "close", "open"]] = [96.5, 97.9, 97, 97]
    opt = PivotSupplements()
    assert select_picks(frame.assign(action="HOLD"), supplements=opt).event.tolist() == [BUY_TURN]
    blocked = select_picks(frame, supplements=opt)
    assert blocked.event.tolist() == [BOTTOM_TURN] and blocked.date.iloc[0] == frame.date.iloc[91]
    assert opt.followups.empty


@pytest.mark.parametrize("event", [BUY_TURN, SELL_TURN, TOP_TURN, TREND_BUY, BASE_BREAKOUT])
def test_linked_reference_never_overrides_another_event_or_its_cooldown(event):
    for offset in [0, 1]:
        existing = np.full(6, NO_TURN, dtype=object)
        existing[3] = BOTTOM_TURN
        existing[5 - offset] = event
        kept, _ = _price_confirmations(
            existing, np.array([0, 0, 0, 0, 0, 2]), np.arange(6.0), np.ones(6),
            TurningPointConfig(),
        )
        assert not kept.any()


@pytest.mark.parametrize("linked_day", [0, 1, 2])
def test_only_the_active_low_is_exempt_from_gap_and_path_rearm(linked_day):
    day = np.arange(25)
    original = np.full(len(day), NO_TURN, dtype=object)
    original[24 - linked_day] = BOTTOM_TURN
    close = np.full(len(day), 100.0)

    def fires():
        kept, _ = _price_confirmations(
            original, 2 * (day == 24), close, np.ones(len(day)), TurningPointConfig(),
        )
        return kept[-1]

    assert fires()
    original[21] = BOTTOM_TURN  # Before the current anchor.
    assert not fires()
    original[21] = NO_TURN
    original[5] = BUY_TURN
    close[18] = 102
    assert not fires()  # 19 sessions, exactly 2 ATR.
    close[18] = 102.01
    assert fires()
    close[18] = 100
    original[5], original[4] = NO_TURN, BUY_TURN
    assert fires()  # 20-session timeout.


def test_followup_and_blocked_reference_both_count_for_subsequent_cooldown():
    existing = np.full(9, NO_TURN, dtype=object)
    existing[1] = BOTTOM_TURN
    ages = np.array([0, 0, 0, 2, 0, 0, 1, 0, 1])
    close = np.array([100, 100, 100, 100, 103, 103, 103, 103, 103], dtype=float)
    kept, later = _price_confirmations(existing, ages, close, np.ones(9), TurningPointConfig())
    assert np.flatnonzero(kept).tolist() == [3, 8]
    assert np.flatnonzero(later).tolist() == [3]
    existing[0], existing[3] = SELL_TURN, BOTTOM_TURN
    kept, _ = _price_confirmations(existing, ages, close, np.ones(9), TurningPointConfig())
    assert np.flatnonzero(kept).tolist() == [8]


@pytest.mark.parametrize("bottom", [True, False])
def test_anchor_expires_replaces_and_is_consumed_before_priority(bottom):
    n = 66
    extreme = np.full(n, 100.0)
    extreme[59] = 90 if bottom else 110
    start = np.arange(n) == 59
    proof = np.zeros(n, dtype=bool)

    def fires():
        return np.flatnonzero(_reversal_ages(
            extreme, start, np.full(n, 100.0), np.ones(n), proof, bottom=bottom,
        )).tolist()

    proof[59] = True
    proof[63:] = True
    assert fires() == []  # Neither the anchor nor day four is eligible.
    proof[62] = True
    assert fires() == [62]
    proof[60:] = True
    assert fires() == [60]
    extreme[60] = extreme[59]
    assert fires() == []
    extreme[60] += -1 if bottom else 1
    start[60] = True
    assert fires() == [61]


def _panel():
    """An original volume buy, a price-confirmed buy and a shadow high."""
    peer = _bars().assign(
        p_pivot_low=0.15, p_pivot_high=0.15, pivot_low_score=0.07, pivot_high_score=0.07,
    )
    low = peer.assign(symbol="LOW", pivot_low_score=0.05, pivot_high_score=0.05, score=-0.987654)
    low.loc[42, "low"] = 95
    low.loc[60, ["low", "close", "high"]] = [96, 96.5, 97.5]
    low.loc[61, ["low", "close", "high"]] = [97, 99, 99.4]
    low.loc[61, "action"] = "SELL"
    high = peer.assign(symbol="HIGH", pivot_low_score=0.05, pivot_high_score=0.05, score=-0.99)
    high.loc[50, "low"] = 94
    high.loc[60, ["low", "close", "high"]] = [101, 103.5, 104]
    high.loc[61, "pivot_high_score"] = 0.6  # Only the weighted head wakes up.
    close = np.r_[np.linspace(140.0, 110.0, 60), 90.0, 93.0]
    core = peer.assign(symbol="CORE", close=close, low=close - 1, high=close + 1)
    core.loc[60, "high"] = 100
    core.loc[61, ["low", "volume"]] = [89.5, 3000]
    frame = pd.concat([low, peer, high, core], ignore_index=True)
    return frame.assign(
        price=frame.close, open=frame.close, p_up=0.5, swing_pos_hat=0.5,
        exp_gain_pct=0.05, exp_loss_pct=-0.02, exp_amplitude_pct=0.07,
    )


def test_delayed_high_requires_unconvinced_high_then_head_and_breakdown():
    frame = _panel()
    frame = frame[frame.symbol.eq("HIGH")].reset_index(drop=True)
    frame["_p_pivot_high_q"] = 0.5
    conviction = np.arange(len(frame)) == 61
    atr = np.ones(len(frame))

    def fires():
        _, top = _proposals(frame, atr, conviction, TurningPointConfig())
        return np.flatnonzero(top).tolist()

    atr[59] = 4.01
    assert fires() == []
    atr[59] = 4
    assert fires() == [61]  # Position has already fallen from 95% to 60%.
    conviction[60] = True
    assert fires() == []
    conviction[60] = False
    frame.loc[60, "low"] = 100
    assert fires() == []  # Close must be strictly below yesterday's low.
    frame.loc[60, "low"] = 101
    frame.loc[61, ["low", "close", "high"]] = [96.5, 98, 98.99]
    assert fires() == []  # 40% position needs the wide-bar waiver.
    frame.loc[61, "high"] = 99
    assert fires() == [61]
    frame.loc[61, ["low", "close", "high"]] = [94.5, 95, 97]
    assert fires() == []  # Even a wide bar has a floor.
    frame.loc[61, ["low", "close", "high"]] = [99.5, 100, 100.5]
    frame.loc[15, "high"] = 140
    assert fires() == []  # The anchor fails the longer context gate.


def test_shadow_high_needs_model_evidence_even_on_a_strong_sell():
    frame = _panel()
    frame = frame[frame.symbol.isin(["HIGH", "PEER"])].copy()
    target = frame.date.max()
    opt = PivotSupplements()
    assert select_picks(frame, supplements=opt).empty
    assert opt.shadow_tops.tolist() == [("HIGH", target)]
    frame.loc[frame.date.eq(target), "action"] = "STRONG_SELL"
    frame.loc[frame.symbol.eq("HIGH"), "pivot_high_score"] = 0.05
    select_picks(frame, supplements=opt)
    assert opt.shadow_tops.empty
    legacy = frame.drop(columns=["p_pivot_low", "p_pivot_high"])
    assert select_picks(legacy, supplements=opt).empty
    assert opt.shadow_tops.empty


def test_shadow_high_does_not_start_a_public_cooldown():
    panel = _panel()
    panel = panel[panel.symbol.isin(["HIGH", "PEER"])]
    peak_alert = panel.date.max()
    frames = [panel]
    for lag, prices in [(1, [96, 96.5, 97]), (2, [97, 100, 100.5])]:
        day = panel[panel.date.eq(peak_alert)].copy()
        day["date"] += pd.offsets.BDay(lag)
        day.loc[day.symbol.eq("HIGH"), ["low", "close", "high", "pivot_high_score"]] = [
            *prices, 0.05,
        ]
        frames.append(day.assign(open=day.close, price=day.close))
    panel = pd.concat(frames, ignore_index=True)
    daily_mode = PivotSupplements()
    picks = select_picks(panel, supplements=daily_mode)
    assert daily_mode.shadow_tops.tolist() == [("HIGH", peak_alert)]
    assert picks.event.tolist() == [BUY_TURN]
    assert picks.date.tolist() == [peak_alert + pd.offsets.BDay(2)]


def test_price_confirmation_preserves_original_rank_cap_and_prefix():
    frame = _panel()
    baseline = select_picks(frame)
    assert baseline.event.tolist() == [BUY_TURN]
    opt = PivotSupplements()
    public = select_picks(frame, model="pivot", supplements=opt)
    assert public.event.tolist() == [BUY_TURN, BUY_TURN]
    assert public.symbol.tolist() == ["CORE", "LOW"]
    assert public.score.abs().iloc[0] < public.score.abs().iloc[1]
    assert opt.additions.tolist() == [("LOW", frame.date.max())]
    assert opt.shadow_tops.tolist() == [("HIGH", frame.date.max())]
    pd.testing.assert_frame_equal(public.iloc[:1], baseline)
    pd.testing.assert_frame_equal(select_picks(frame, max_per_side=1, supplements=opt), baseline)
    future = frame[frame.date.eq(frame.date.max())].copy()
    future["date"] += pd.offsets.BDay()
    future["pivot_high_score"] = 1.0
    extended = select_picks(pd.concat([frame, future], ignore_index=True), supplements=opt)
    pd.testing.assert_frame_equal(extended[extended.date <= frame.date.max()], public)
    pd.testing.assert_frame_equal(select_picks(frame), baseline)


def test_gaps_reset_both_supplements_but_not_original_events():
    panel = _panel()
    opt = PivotSupplements()
    missed = panel.date.eq(panel.date.min() + pd.offsets.BDay(10)) & panel.symbol.isin(
        ["LOW", "HIGH"]
    )
    assert select_picks(panel[~missed], supplements=opt).symbol.tolist() == ["CORE"]
    assert opt.shadow_tops.empty


def _mixed_lows():
    same = _guarded_low().assign(symbol="SAME", score=0.02)
    same["date"] += pd.offsets.BDay()
    weak = same.assign(symbol="WEAK", score=0.05)
    weak.loc[91, "high"] = 100
    later = _guarded_low(lag=2).assign(symbol="LATER", score=-0.95)
    empty = same.assign(symbol="EXTRA", score=0.45, action="HOLD")
    frame = pd.concat([same, later, empty, weak], ignore_index=True).drop(columns="atr_pct_label")
    return frame.assign(
        price=frame.close, p_up=0.5, swing_pos_hat=0.5, exp_gain_pct=0.05,
        exp_loss_pct=-0.02, exp_amplitude_pct=0.07,
    )


def test_in_place_and_later_confirmations_preserve_old_slots_and_history(monkeypatch):
    panel = _mixed_lows()
    date = panel.date.max()
    for cap in (1, 2, 3, 4):
        picks = select_picks(panel, max_per_side=cap, supplements=PivotSupplements())
        today = picks[picks.date.eq(date)]
        assert today.symbol.tolist() == ["WEAK", "SAME", "EXTRA", "LATER"][:cap]
        assert today.event.tolist() == [BOTTOM_TURN, BUY_TURN, BUY_TURN, BUY_TURN][:cap]
    monkeypatch.setattr(backfill, "load_walkforward", lambda *args: panel)
    history = backfill.build_historical_picks(with_outcomes=False)
    assert history.symbol.tolist() == ["LATER", "WEAK", "SAME"]
    assert history.event.eq(BOTTOM_TURN).all() and not history.actionable.any()


def _publish(panel, monkeypatch, tmp_path, *, pinned=False, gap=False):
    target = str(panel.date.max().date())
    paths = Paths(
        collector_data=tmp_path, training_data=tmp_path, artifacts=tmp_path / "artifacts",
        predictions_dir=tmp_path / "predictions", picks_dir=tmp_path / "picks",
    )
    calendar = paths.calendar_path("us")
    calendar.parent.mkdir()
    calendar.write_text("\n".join(panel.date.dt.strftime("%Y-%m-%d").unique()))
    if gap:
        # The exchange was open but every symbol missed the session.
        panel = panel[panel.date.ne(panel.date.min() + pd.offsets.BDay(10))]
    prior = str((panel.date.max() - pd.offsets.BDay()).date())
    snapshots = [
        paths.daily_picks_dir(prior) / "us_pivot.csv",
        paths.daily_predictions_dir("us", prior) / "us_pivot.csv",
    ]
    for path in snapshots:
        path.parent.mkdir(parents=True)
        path.write_text("previous snapshot")
    monkeypatch.setattr(daily, "build_inference_dataset", lambda **kwargs: panel)
    store = Mock()
    store.write_picks.side_effect = len
    store.write_alpharank.side_effect = len
    notify = Mock()
    run = daily.run_daily(
        settings=Settings(market="us", max_per_side=0, campaign_events_enabled=False),
        paths=paths, end_date=target if pinned else None,
        clock=lambda: pd.Timestamp(target, tz="UTC") + pd.Timedelta(days=1),
        store_factory=lambda settings: store, notifier=notify,
        model_loader=lambda **kwargs: (object(), {}),
        panel_scorer=lambda model, data, **kwargs: data,
        alpha_model_loader=lambda **kwargs: (object(), {}),
        alpha_scorer=lambda model, data: data[["date", "symbol", "close"]].assign(
            return_hat=0.1, rank_hat=0.2, p_top=0.3, alpha_score=0.5, alpha_consensus=0.5,
        ),
    )
    assert run.status == daily.STATUS_SUCCESS and run.delivered, run.error
    assert all(path.read_text() == "previous snapshot" for path in snapshots)
    published = pd.read_csv(run.picks_file)
    assert published.columns.tolist() == PICK_COLUMNS
    documents = store.write_picks.call_args.args[0]
    assert all(doc["date"] == target for doc in documents)
    assert published.date.eq(target).all() and published.symbol.is_unique
    return published, documents, notify.call_args.args[0]["results"], pd.read_csv(run.artifact)


@pytest.mark.parametrize("pinned", [False, True])
def test_daily_linked_lows_publish_once_and_only_on_the_actual_close(monkeypatch, tmp_path, pinned):
    csv, documents, status, _ = _publish(_mixed_lows(), monkeypatch, tmp_path, pinned=pinned)
    symbols = ["WEAK", "SAME"] if pinned else ["WEAK", "SAME", "EXTRA", "LATER"]
    events = [BOTTOM_TURN] * 2 if pinned else [BOTTOM_TURN, BUY_TURN, BUY_TURN, BUY_TURN]
    assert csv.symbol.tolist() == [doc["symbol"] for doc in documents] == symbols
    assert csv.event.tolist() == csv.pivot_event.tolist() == events
    assert [row["event"] for row in status["top_buys"]] == events
    assert status["counts"][BUY_TURN] == events.count(BUY_TURN)
    assert status["counts"][BOTTOM_TURN] == events.count(BOTTOM_TURN)
    for rank, (doc, event) in enumerate(zip(documents, events, strict=True), 1):
        assert doc["rank"] == rank and doc["direction"] == "long"
        assert doc["event"] == doc["pivot_event"] == event
        assert doc["actionable"] is (event == BUY_TURN)
        assert doc["kind"] == ("reversal" if event == BUY_TURN else "detection")
    assert documents[1]["action"] == "HOLD" and documents[1]["score"] == 0.02


@pytest.mark.parametrize("mode", ["automatic", "quiet", "gap", "pinned"])
def test_daily_confirmations_are_forward_only_and_shadow_is_prediction_only(
    monkeypatch, tmp_path, mode,
):
    panel = _panel()
    if mode == "quiet":
        panel = panel[panel.symbol.isin(["HIGH", "PEER"])]
    published, documents, status, scores = _publish(
        panel, monkeypatch, tmp_path, pinned=mode == "pinned", gap=mode == "gap",
    )
    shadow = "pivot_high_memory_shadow"
    if mode == "pinned":
        assert shadow not in scores
    else:
        assert scores.loc[scores[shadow], "symbol"].tolist() == ([] if mode == "gap" else ["HIGH"])
    assert "session" not in scores and shadow not in panel
    expected = [] if mode == "quiet" else [BUY_TURN]
    if mode == "automatic":
        expected.append(BUY_TURN)
    assert published.event.tolist() == expected
    assert [doc["event"] for doc in documents] == expected
    assert all(shadow not in doc for doc in documents)
    assert all(doc["symbol"] != "HIGH" for doc in documents)
    assert status["top_sells"] == [] and status["counts"][TOP_TURN] == 0
    assert [row["event"] for row in status["top_buys"]] == expected
    if mode == "automatic":
        assert [doc["symbol"] for doc in documents] == ["CORE", "LOW"]
        assert published.symbol.tolist() == ["CORE", "LOW"]
        assert published.actionable.all()
        confirmed = documents[1]
        assert confirmed["signal_model"] == "pivot"
        assert confirmed["event"] == confirmed["pivot_event"] == BUY_TURN
        assert confirmed["kind"] == "reversal" and confirmed["direction"] == "long"
        assert confirmed["actionable"] is True and confirmed["rank"] == 2
        assert confirmed["action"] == "SELL" and confirmed["score"] == -0.9877
        assert status["counts"][BUY_TURN] == 2 and status["counts"][BOTTOM_TURN] == 0
        assert status["top_buys"][1]["symbol"] == "LOW"
