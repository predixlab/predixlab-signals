"""Close-time hypotheses for the offline event study, not registered signals."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from predixlab_signals.research.replay import HORIZON, KEY, contiguous_runs
from predixlab_signals.signals.models.pivot import BASE_BREAKOUT, BUY_TURN, SELL_TURN, TREND_BUY

STRESS_RESISTANCE = "STRESS_RESISTANCE"
GAP_ACCEPTANCE = "GAP_ACCEPTANCE"
BREAK_FAILURE = "BREAK_FAILURE"
RANGE_HISTORY = 120


def price_context(panel: pd.DataFrame) -> pd.DataFrame:
    """Causal price/volume context on the whole observed cross-section."""
    keys = pd.MultiIndex.from_frame(panel[KEY])
    if not keys.is_unique or not keys.is_monotonic_increasing:
        raise ValueError("Expected one row per symbol/session in symbol, date order")
    f = panel[KEY + ["session", "open", "high", "low", "close", "volume"]].copy()
    f["atr"] = panel["atr_pct_label"] * f["close"]
    f["run"] = contiguous_runs(f)
    bars = f.groupby("run", sort=False)
    f["ready"] = bars.cumcount().ge(59)
    f["prev"] = bars["close"].shift()
    f["prev_atr"] = bars["atr"].shift()
    f["close_3"] = bars["close"].shift(3)
    f["location"] = (f["close"] - f["low"]) / (f["high"] - f["low"]).replace(0, np.nan)
    f["volume_ratio"] = f["volume"] / bars["volume"].transform(
        lambda v: v.shift().rolling(20).mean().replace(0, np.nan)
    )
    for window in (4, 20):
        f[f"low_{window}"] = bars["low"].transform(lambda s: s.rolling(window).min())
        f[f"high_{window}"] = bars["high"].transform(lambda s: s.rolling(window).max())
    f["prior_high_60"] = bars["high"].transform(lambda s: s.shift().rolling(60).max())
    f["prior_high_20"] = f["high_20"].groupby(f["run"]).shift()
    f["break_level"] = f["high_20"].groupby(f["run"]).shift(2)
    rising = f["close"].gt(f["prev"]).astype(float).where(f["prev"].notna())
    daily = rising.groupby(f["date"])
    f["breadth"] = daily.transform("mean")
    f["names"] = daily.transform("count")
    prior_return = f["prev"] / bars["close"].shift(21) - 1.0
    f["prior_rank"] = prior_return.groupby(f["date"]).rank(pct=True)
    return f


def _after_quiet(raw: pd.Series, run: pd.Series, days: int) -> pd.Series:
    prior = raw.groupby(run).transform(lambda s: s.shift().rolling(days).sum())
    return raw.eq(1) & prior.eq(0)


def range_surge(level: pd.Series, run: pd.Series) -> pd.Series:
    """First alert after ten quiet sessions, independently for forecast and ATR."""
    threshold = level.groupby(run).transform(
        lambda s: s.shift().rolling(RANGE_HISTORY).quantile(0.90)
    )
    raw = level.gt(threshold).astype(float).where(level.notna() & threshold.notna())
    return _after_quiet(raw, run, HORIZON)


def event_setups(
    f: pd.DataFrame, published: pd.Series
) -> dict[str, tuple[pd.Series, pd.Series]]:
    """Return (trigger, simpler peer) masks. Peers exclude cooled raw triggers too."""
    stress = (f["names"] >= 100) & (f["breadth"] <= 0.20) & (f["close"] > f["prev"])
    gap = (f["open"] >= f["prev"] + f["prev_atr"]) & (f["low"] > f["prev"])
    pullback = (f["prev"] > f["break_level"]) & (f["close"] < f["prev"])
    candidates = {
        STRESS_RESISTANCE: (stress, (f["prior_rank"] >= 0.75) & (f["location"] >= 2 / 3)),
        GAP_ACCEPTANCE: (
            gap,
            (f["close"] >= f["open"]) & (f["location"] >= 0.70) & (f["volume_ratio"] >= 1.5),
        ),
        BREAK_FAILURE: (
            pullback,
            (f["close"] < f["break_level"]) & (f["location"] <= 1 / 3) & (f["volume_ratio"] >= 1),
        ),
    }
    setups = {}
    for event, simple in (
        (TREND_BUY, f["close"] > f["prior_high_60"]),
        (BASE_BREAKOUT, f["high"] > f["prior_high_20"]),
    ):
        fired = published.eq(event)
        setups[event] = (fired, simple & ~fired)
    for event, (simple, extra) in candidates.items():
        raw = simple & extra
        setups[event] = (_after_quiet(raw, f["run"], 5), simple & ~raw)
    return setups


def turn_features(f: pd.DataFrame, scores: pd.DataFrame, event: str) -> pd.DataFrame:
    """Same-day evidence, oriented so recovery is positive on either side."""
    if event not in (BUY_TURN, SELL_TURN):
        raise ValueError("Expected a confirmed turn side")
    buy = event == BUY_TURN
    side, opposite, sign = ("low", "high", 1) if buy else ("high", "low", -1)
    extreme = f[f"{side}_4"]
    x = pd.DataFrame(index=f.index)
    x["confirmed"] = scores["event"].eq(event)
    x["fresh"] = extreme.eq(f[f"{side}_20"])
    x["recovery"] = sign * (f["close"] - extreme) / f["atr"]
    x["range"] = sign * (f[f"{opposite}_20"] - extreme) / f["atr"]
    x["move_1"] = sign * (f["close"] - f["prev"]) / f["atr"]
    x["move_3"] = sign * (f["close"] - f["close_3"]) / f["atr"]
    x["location"] = sign * (f["location"].fillna(0.5) - 0.5)
    x["volume"] = np.log1p(f["volume_ratio"])
    x["breadth"] = sign * (f["breadth"] - 0.5)
    for name in (side, opposite):
        x[name] = scores[f"pivot_{name}_score"].groupby(f["date"]).rank(pct=True)
    return x


def confirmation_candidates(
    features: pd.DataFrame, fit_labels: pd.Series
) -> tuple[pd.DataFrame, float]:
    """Fit on resolved earlier events only. No test labels or daily budgets."""
    fit = features.loc[fit_labels.index]
    count = int(fit["confirmed"].sum())
    if not 0 < count < len(fit) or fit_labels.nunique() != 2:
        raise ValueError("Need both event statuses and both outcomes in the fitting folds")
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500))
    model.fit(fit, fit_labels)
    flags = pd.DataFrame(index=features.index)
    flags["probability"] = model.predict_proba(features)[:, 1]
    fit_scores = flags.loc[fit.index, "probability"].to_numpy()
    cutoff = float(np.sort(fit_scores)[-count])
    rates = fit_labels.groupby(fit["confirmed"]).mean()
    flags["status_rate"] = features["confirmed"].map(rates)
    flags["price_rule"] = features["fresh"] & features["recovery"].ge(1.0)
    flags["reselect"] = flags["probability"].ge(cutoff)
    flags["add_only"] = features["confirmed"] | flags["probability"].ge(0.75)
    return flags, cutoff
