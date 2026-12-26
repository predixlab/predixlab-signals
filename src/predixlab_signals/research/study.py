"""Compare frozen confirmation and independent event candidates on the US replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from predixlab_signals.research.candidates import (
    BREAK_FAILURE,
    RANGE_HISTORY,
    confirmation_candidates,
    event_setups,
    price_context,
    range_surge,
    turn_features,
)
from predixlab_signals.research.replay import CHECK_FOLDS, FIT_FOLDS, HORIZON, KEY, STUDY_DIR
from predixlab_signals.signals.models.pivot import (
    BASE_BREAKOUT,
    BOTTOM_TURN,
    BUY_TURN,
    NO_TURN,
    PIVOT_EVENTS,
    SELL_TURN,
    TOP_TURN,
    TREND_BUY,
)
from predixlab_signals.signals.picks import select_picks

TOLERANCE = 3
PER_LEG = 0.001
SCORING_COLUMNS = KEY + [
    "open", "high", "low", "close", "volume", "atr_pct_label", "score", "action",
    "p_pivot_low", "p_pivot_high", "pivot_low_score", "pivot_high_score",
]


def _mean(values: pd.Series) -> float | None:
    return float(values.mean()) if values.notna().any() else None


def _near(mask: pd.Series, runs: pd.Series, tolerance: int = TOLERANCE) -> pd.Series:
    return mask.groupby(runs).transform(
        lambda s: s.rolling(2 * tolerance + 1, center=True, min_periods=1).max()
    ).astype(bool)


def turn_support(f: pd.DataFrame, panel: pd.DataFrame) -> pd.Series:
    resolved = f["ready"] & panel["truth"].notna()
    width = 2 * TOLERANCE + 1
    return resolved.groupby([f["run"], panel["fold"]]).transform(
        lambda s: s.rolling(width, center=True).sum()
    ).eq(width)


def match_delays(calls: np.ndarray, turns: np.ndarray) -> np.ndarray:
    """Maximum-cardinality ordered match of two sorted session lists for one side."""
    delays = np.full(len(calls), np.nan)
    j = 0
    for i, call in enumerate(calls):
        while j < len(turns) and turns[j] < call - TOLERANCE:
            j += 1
        if j < len(turns) and turns[j] <= call + TOLERANCE:
            delays[i] = call - turns[j]
            j += 1
    return delays


def _matched_calls(block: pd.DataFrame, variant: str) -> pd.Series:
    delays = pd.Series(np.nan, index=block.index)
    relevant = block[block[variant] | block["extreme"]]
    for _, group in relevant.groupby("symbol", sort=False):
        calls = group.loc[group[variant], "session"]
        delays.loc[calls.index] = match_delays(
            calls.to_numpy(),
            group.loc[group["extreme"], "session"].to_numpy(),
        )
    return delays.dropna()


def paired_sensitivity(
    block: pd.DataFrame, matches: dict[str, pd.Series], sessions: pd.Index
) -> dict:
    """Resample the same full cross-sections for both rules; do not rematch duplicates."""
    daily = block.groupby("session")[["baseline", "reselect", "extreme"]].sum()
    daily = daily.reindex(sessions, fill_value=0)
    covered = {}
    for name in ("baseline", "reselect"):
        delays = matches[name]
        calls = block.loc[delays.index, "session"]
        pivots = calls - delays.astype(int)
        covered[name] = pd.MultiIndex.from_arrays([block.loc[calls.index, "symbol"], pivots])
        # Credit precision to the signal day and recall to the real extreme's day.
        daily[f"{name}_hits"] = calls.value_counts().reindex(sessions, fill_value=0)
        daily[f"{name}_covered"] = pivots.value_counts().reindex(sessions, fill_value=0)

    blocks = daily.groupby(np.arange(len(daily)) // 20).sum()
    draws = np.random.default_rng(7).integers(len(blocks), size=(5000, len(blocks)))
    sampled = pd.DataFrame(blocks.to_numpy()[draws].sum(axis=1), columns=blocks.columns)
    valid = sampled[["baseline", "reselect", "extreme"]].gt(0).all(axis=1)
    sample = sampled[valid]
    precision = (
        sample["reselect_hits"] / sample["reselect"] - sample["baseline_hits"] / sample["baseline"]
    )
    recall = (sample["reselect_covered"] - sample["baseline_covered"]) / sample["extreme"]
    return {
        "newly_covered": len(covered["reselect"].difference(covered["baseline"])),
        "lost_coverage": len(covered["baseline"].difference(covered["reselect"])),
        "blocks": len(blocks), "valid_draws": len(sample),
        "precision_delta_95": precision.quantile([0.025, 0.975]).tolist() if len(sample) else None,
        "recall_delta_95": recall.quantile([0.025, 0.975]).tolist() if len(sample) else None,
    }


def _turn_metrics(block: pd.DataFrame, variant: str, delays: pd.Series) -> dict:
    selected = block[variant]
    n, pivots = int(selected.sum()), int(block["extreme"].sum())
    hits = len(delays)
    return {
        "calls": n, "pivots": pivots, "hits": hits, "unmatched": n - hits,
        "duplicate_hits": int((selected & block["near"]).sum()) - hits,
        "added": int((selected & ~block["baseline"]).sum()),
        "removed": int((~selected & block["baseline"]).sum()),
        "precision": hits / n if n else None, "recall": hits / pivots if pivots else None,
        "delay": float(np.mean(delays)) if hits else None,
        "absolute_delay": float(np.mean(np.abs(delays))) if hits else None,
        "delay_counts": [int(delays.eq(i).sum()) for i in range(-TOLERANCE, TOLERANCE + 1)],
    }


def _probability(y: pd.Series, p: pd.Series) -> dict:
    return {
        "n": len(y), "rate": _mean(y), "forecast": _mean(p),
        "brier": _mean((p - y.astype(float)) ** 2),
        "auc": float(roc_auc_score(y, p)) if y.nunique() == 2 else None,
    }


def study_turns(panel: pd.DataFrame, f: pd.DataFrame, event: str, reference: str) -> dict:
    support = turn_support(f, panel)
    block = panel[["symbol", "session"]].copy()
    block["extreme"] = support & panel["truth"].eq(-1 if event == BUY_TURN else 1)
    block["near"] = _near(block["extreme"], f["run"])
    block["baseline"] = panel["event"].eq(event)
    block["reference"] = panel["event"].eq(reference)
    pool = f["ready"] & (block["baseline"] | block["reference"])
    fit = pool & support & panel["fold"].isin(FIT_FOLDS)
    x = turn_features(f, panel, event)
    flags, threshold = confirmation_candidates(x.loc[pool], block.loc[fit, "near"])
    variants = ["baseline", "reference", "price_rule", "reselect", "add_only"]
    for name in variants[2:]:
        block[name] = flags[name].reindex(block.index, fill_value=False)
    if "original" in panel:
        variants.append("original")
        block["original"] = panel["original"].eq(event)
    report = {"fit_events": int(fit.sum()), "threshold": threshold, "checks": {}}
    for fold in CHECK_FOLDS:
        current = panel["fold"].eq(fold)
        scoped = block[current & support]
        sessions = pd.Index(panel.loc[current, "session"].unique()).sort_values()
        matches = {name: _matched_calls(scoped, name) for name in variants}
        y = block.loc[current & pool & support, "near"]
        report["checks"][fold] = {
            "eligible_rows": len(scoped),
            "excluded_confirmations": int((current & ~support & block["baseline"]).sum()),
            "model": _probability(y, flags.loc[y.index, "probability"]),
            "status_only": _probability(y, flags.loc[y.index, "status_rate"]),
            "reselect_paired": paired_sensitivity(scoped, matches, sessions),
            **{name: _turn_metrics(scoped, name, matches[name]) for name in variants},
        }
    return report


def forward_outcomes(f: pd.DataFrame, fold: pd.Series) -> pd.DataFrame:
    """Long-side diagnostics; missing bars or a fold boundary censor the entire path."""
    bars = f.groupby([f["run"], fold])
    entry = bars["open"].shift(-1).astype(float)
    exit_close = bars["close"].shift(-HORIZON)
    lowest = bars["low"].transform(lambda s: s.rolling(HORIZON).min().shift(-HORIZON))
    out = f[["date"]].copy()
    out["net"] = exit_close / entry - 1.0 - 2 * PER_LEG
    out["loss_5pct"] = (lowest <= 0.95 * entry).astype(float).where(lowest.notna())
    return out


def _cohort(
    outcomes: pd.DataFrame, selected: pd.Series, peers: pd.Series, primary: str
) -> dict:
    rows = outcomes[selected].dropna()
    control = outcomes[peers].dropna().groupby("date")[["net", "loss_5pct"]].mean()
    paired = rows.join(control.add_suffix("_control"), on="date", how="inner")
    delta = paired[primary] - paired[f"{primary}_control"]
    by_month = delta.groupby(paired["date"].dt.to_period("M")).mean()
    return {
        "fired": int(selected.sum()), "complete": len(rows), "days": int(rows["date"].nunique()),
        "mean_net": _mean(rows["net"]), "win_rate": _mean(rows["net"] > 0),
        "net_p05": float(rows["net"].quantile(0.05)) if len(rows) else None,
        "loss_5pct": _mean(rows["loss_5pct"]),
        "paired": len(paired), "paired_days": int(paired["date"].nunique()),
        "paired_net": _mean(paired["net"]), "peer_net": _mean(paired["net_control"]),
        "paired_loss_5pct": _mean(paired["loss_5pct"]),
        "peer_loss_5pct": _mean(paired["loss_5pct_control"]),
        "primary_delta": _mean(delta), "positive_months": int((by_month > 0).sum()),
        "months": len(by_month),
    }


def study_setups(panel: pd.DataFrame, f: pd.DataFrame, outcomes: pd.DataFrame) -> dict:
    fired = panel["event"].ne(NO_TURN)
    # Exclusively retrospective: a following Pivot cannot change a trigger.
    novel = ~_near(fired, f["run"])
    results = {}
    for name, (signals, peers) in event_setups(f, panel["event"]).items():
        primary = "loss_5pct" if name == BREAK_FAILURE else "net"
        checks = {}
        for fold in CHECK_FOLDS:
            eligible = f["ready"] & panel["fold"].eq(fold)
            selected, other = signals & eligible, peers & eligible
            stats = _cohort(outcomes, selected, other, primary)
            if name not in (TREND_BUY, BASE_BREAKOUT):
                complete = selected & outcomes["net"].notna()
                stats["same_day"] = panel.loc[complete & fired, "event"].value_counts().to_dict()
                stats["novel"] = _cohort(outcomes, selected & novel, other & novel, primary)
            checks[fold] = stats
        results[name] = {"primary": primary, "checks": checks}
    return results


def range_outcomes(f: pd.DataFrame, fold: pd.Series) -> pd.DataFrame:
    """Forward high-low range, compared with completed ranges observable at the close."""
    bars = f.groupby("run")
    high = bars["high"].transform(lambda s: s.rolling(HORIZON).max())
    low = bars["low"].transform(lambda s: s.rolling(HORIZON).min())
    recent = (high - low) / bars["close"].shift(HORIZON)
    typical = recent.groupby(f["run"]).transform(lambda s: s.rolling(RANGE_HISTORY).median())
    future = (high - low).groupby([f["run"], fold]).shift(-HORIZON) / f["close"]
    absolute = future.ge(0.10)
    return pd.DataFrame({
        "typical": typical,
        "big": absolute.astype(float).where(future.notna()),
        "hit": (absolute & future.ge(1.5 * typical)).astype(float).where(future.notna() & typical.notna()),
    })


def pair_range_alerts(alerts: pd.DataFrame) -> pd.DataFrame:
    """Pair exclusive alerts on decision-day ATR before consulting outcomes."""
    exclusive = alerts[alerts["model"] != alerts["atr"]].sort_values(["date", "atr_pct", "symbol"])
    pairs = []
    for _, day in exclusive.groupby("date", sort=False):
        model = list(day.loc[day["model"], "atr_pct"].items())
        atr = list(day.loc[day["atr"], "atr_pct"].items())
        i = j = 0
        while i < len(model) and j < len(atr):
            left, a = model[i]
            right, b = atr[j]
            if max(a, b) <= 1.10 * min(a, b):
                pairs.append((left, right))
                i += 1
                j += 1
            elif a < b:
                i += 1
            else:
                j += 1
    return pd.DataFrame(pairs, columns=["model", "atr"], dtype=int)


def _range_stats(rows: pd.DataFrame) -> dict:
    return {
        "n": len(rows), "days": int(rows["date"].nunique()),
        "hits": int(rows["hit"].sum()), "precision": _mean(rows["hit"]),
        "absolute_rate": _mean(rows["big"]), "mean_atr": _mean(rows["atr_pct"]),
        "mean_typical_range": _mean(rows["typical"]),
    }


def study_ranges(panel: pd.DataFrame, f: pd.DataFrame) -> dict:
    alerts = panel[KEY + ["atr_pct"]].copy()
    alerts["model"] = range_surge(panel["exp_amplitude_pct"], f["run"])
    alerts["atr"] = range_surge(panel["atr_pct"], f["run"])
    pairs = pair_range_alerts(alerts)
    observed = alerts.join(range_outcomes(f, panel["fold"]))
    ready = f.groupby("run").cumcount().ge(RANGE_HISTORY + HORIZON)
    pivot = panel["event"].ne(NO_TURN)
    near_pivot = _near(pivot, f["run"])
    near = {k: _near(alerts[k], f["run"], HORIZON - 1) for k in ("model", "atr")}
    results = {}
    for fold in CHECK_FOLDS:
        eligible = ready & panel["fold"].eq(fold)
        complete = eligible & observed["hit"].notna()
        paired = pairs[
            pairs["model"].isin(observed.index[complete])
            & pairs["atr"].isin(observed.index[complete])
        ]
        result = {"universe": _range_stats(observed[complete])}
        for name, other in (("model", "atr"), ("atr", "model")):
            fired = alerts[name] & complete
            result[name] = {
                "fired": int((alerts[name] & eligible).sum()),
                **_range_stats(observed[fired]),
                "same_day_other": int((fired & alerts[other]).sum()),
                "same_day_pivot": int((fired & pivot).sum()),
                "outside_pivot_window": int((fired & ~near_pivot).sum()),
                "non_overlapping": _range_stats(observed[fired & ~near[other]]),
                "paired": _range_stats(observed.loc[paired[name]]),
            }
        results[fold] = result
    return results


def _score_diagnostics(panel: pd.DataFrame, eligible: pd.Series) -> dict:
    results = {}
    for target, probability in (
        ("y_barrier_cs", "p_up"), ("y_barrier", "p_up"),
        ("y_pivot_low_hold", "p_pivot_low"), ("y_pivot_high_hold", "p_pivot_high"),
    ):
        y = panel[target]
        complete = y.isin([-1, 1]) if probability == "p_up" else y.notna()
        sample = panel.loc[eligible & complete]
        results[target] = _probability(sample[target].gt(0), sample[probability])
    return results


def _events(panel: pd.DataFrame, picks: pd.DataFrame) -> pd.Series:
    if picks.empty:
        return pd.Series(NO_TURN, index=panel.index)
    if not picks["event"].isin(PIVOT_EVENTS).all():
        raise ValueError("Unexpected event in Pivot picks")
    joined = panel[KEY].merge(picks[KEY + ["event"]], how="left", on=KEY, validate="one_to_one")
    if joined["event"].notna().sum() != len(picks):
        raise ValueError("Picks outside the replay panel")
    return joined["event"].fillna(NO_TURN)


def study(original: Path | None = None) -> dict:
    panel = pd.read_parquet(STUDY_DIR / "oos.parquet").sort_values(KEY).reset_index(drop=True)
    if sorted(panel["fold"].unique()) != [1, *FIT_FOLDS, *CHECK_FOLDS]:
        raise ValueError("Expected the complete six-fold replay")
    f = price_context(panel)
    panel["event"] = _events(panel, select_picks(panel[SCORING_COLUMNS]))
    if original is not None:
        panel["original"] = _events(panel, pd.read_parquet(original))
    outcomes = forward_outcomes(f, panel["fold"])
    audit = {}
    for fold in CHECK_FOLDS:
        current = panel["fold"].eq(fold)
        snapshot = panel[current]
        audit[fold] = {
            "rows": len(snapshot), "dates": int(snapshot["date"].nunique()),
            "warm": int((current & f["ready"]).sum()),
            "events": snapshot["event"].value_counts().to_dict(),
            "heads": _score_diagnostics(panel, current & f["ready"] & outcomes["net"].notna()),
        }
        if original is not None:
            changed = snapshot[snapshot["event"] != snapshot["original"]]
            audit[fold]["original_to_causal"] = (
                changed["original"] + " -> " + changed["event"]
            ).value_counts().to_dict()
    return {
        "audit": audit,
        BUY_TURN: study_turns(panel, f, BUY_TURN, BOTTOM_TURN),
        SELL_TURN: study_turns(panel, f, SELL_TURN, TOP_TURN),
        "setups": study_setups(panel, f, outcomes),
        "range_surge_exploratory": study_ranges(panel, f),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, help="Optional pre-fix pick keys for a separate audit")
    result = study(parser.parse_args().original)
    output = STUDY_DIR / "results.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {output.name}")
