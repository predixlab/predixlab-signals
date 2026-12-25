"""Reconstruct the fixed US Pivot study panel without fitting a final model."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from predixlab_signals.config import MIN_HISTORY, PATHS
from predixlab_signals.data.csv_data import read_calendar, read_membership
from predixlab_signals.data.dataset import _add_relative_targets, build_dataset
from predixlab_signals.data.loader import load_benchmark, load_panel
from predixlab_signals.features.core import feature_columns
from predixlab_signals.labels.swing import _atr_series, zigzag_pivots
from predixlab_signals.model.pivot_model import DEFAULT_PARAMS
from predixlab_signals.model.trainer import run_walk_forward
from predixlab_signals.model.walkforward import Fold, make_folds

STUDY_DIR = PATHS.artifacts / "us" / "pivot_study"
END = "2026-11-27"
HORIZON = 10
FIT_FOLDS = (2, 3)
CHECK_FOLDS = (4, 5, 6)
SPLIT = dict(horizon=HORIZON, n_folds=6, test_months=12, valid_months=6, expanding=False)
PARAMS = dict(DEFAULT_PARAMS, n_estimators=160, n_jobs=6, deterministic=True, force_col_wise=True)
KEY = ["symbol", "date"]


def contiguous_runs(frame: pd.DataFrame) -> pd.Series:
    """Identify uninterrupted blocks in a symbol/date ordered panel."""
    start = frame["symbol"].ne(frame["symbol"].shift()) | frame["session"].diff().ne(1)
    return start.cumsum()


def eligible_dataset(
    data: pd.DataFrame, raw: pd.DataFrame, calendar: pd.DatetimeIndex
) -> pd.DataFrame:
    age = raw.groupby(contiguous_runs(raw), sort=False).cumcount() + 1
    eligible = raw.loc[raw["is_member"] & age.ge(MIN_HISTORY), KEY]
    data = data.merge(eligible, on=KEY, how="inner", validate="one_to_one").drop(columns="pivot")
    data = data.sort_values(["date", "symbol"], kind="stable").reset_index(drop=True)
    session = pd.Series(calendar.get_indexer(data["date"]))
    if session.lt(0).any():
        raise ValueError("Observation outside the study calendar")
    # Shifted symbol rows are not necessarily consecutive exchange sessions.
    # Invalidate only targets; a stock missing tomorrow is still scored today.
    complete = session.groupby(data["symbol"]).shift(-HORIZON).eq(session + HORIZON)
    targets = [c for c in data if c.startswith(("y_", "fwd_"))]
    data.loc[~complete, targets] = np.nan
    return _add_relative_targets(data)


def check_gaps(folds: list[Fold], calendar: pd.DatetimeIndex) -> None:
    if len(folds) != SPLIT["n_folds"]:
        raise ValueError("Insufficient history for the six fixed folds")
    for fold in folds:
        for end, start in (
            (fold.train_end, fold.valid_start), (fold.valid_end, fold.test_start)
        ):
            gap = calendar.searchsorted(start) - calendar.searchsorted(end, side="right")
            if gap <= HORIZON:
                raise ValueError(f"{fold.describe()}: insufficient trading-session embargo")


def resolved_pivots(raw: pd.DataFrame, folds: list[Fold], calendar: pd.DatetimeIndex) -> pd.Series:
    """Replay the evaluation-only ZigZag on price prefixes, never on future folds."""
    truth = pd.Series(np.nan, index=raw.index)
    for _, bars in raw.groupby(contiguous_runs(raw), sort=False):
        if len(bars) < MIN_HISTORY:
            continue
        atr = _atr_series(bars)
        sessions = bars["session"].to_numpy()
        for fold in folds:
            if fold.index not in FIT_FOLDS + CHECK_FOLDS:
                continue
            cutoff = calendar.searchsorted(fold.test_end, side="right")
            if fold.index == FIT_FOLDS[-1]:
                cutoff -= 5
            start = sessions.searchsorted(calendar.searchsorted(fold.test_start))
            end = sessions.searchsorted(cutoff)
            if start >= end:
                continue
            history = bars.iloc[:end]
            pivots = zigzag_pivots(history["high"], history["low"], atr.iloc[:end])
            confirmed = np.flatnonzero(pivots)
            # Zeros in the still-open leg are not known negatives.
            if confirmed.size:
                resolved = pivots.iloc[start : confirmed[-1] + 1]
                truth.loc[resolved.index] = resolved
    return truth


def replay(root: Path) -> None:
    if STUDY_DIR.resolve().is_relative_to(root.resolve()):
        raise ValueError("Research artifacts must be outside the source data tree")
    calendar = read_calendar(root / "calendar/us.txt")
    calendar = calendar[calendar <= END]
    if (
        calendar.empty
        or calendar[-1] != pd.Timestamp(END)
        or not calendar.is_unique
        or not calendar.is_monotonic_increasing
    ):
        raise ValueError(f"Expected a unique, ordered US calendar through {END}")
    membership = read_membership(root / "instruments/us.txt")
    raw = load_panel(data_root=root, end=END, min_history=1)
    benchmark = load_benchmark(data_root=root, end=END)
    if raw.empty or raw.attrs.get("duplicate_dates_by_symbol") or benchmark.empty:
        raise ValueError("Expected nonempty US bars without duplicate dates and a benchmark")
    raw["session"] = calendar.get_indexer(raw["date"])
    data = eligible_dataset(build_dataset(data_root=root, end=END, horizon=HORIZON), raw, calendar)
    if data.empty or data["date"].max() != calendar[-1]:
        raise ValueError(f"Scored universe must extend through {END}")
    folds = make_folds(data["date"], **SPLIT)
    check_gaps(folds, calendar)
    features = feature_columns(data)
    print(f"Fitting {len(folds)} folds on {len(data):,} member rows, {len(features)} features", flush=True)
    result = run_walk_forward(data, **SPLIT, params=PARAMS, features=features, verbose=False)
    if result.folds != folds or result.predictions["fold"].nunique() != len(folds):
        raise ValueError("One or more study folds were skipped")

    raw["truth"] = resolved_pivots(raw, folds, calendar)
    predictions = result.predictions.merge(
        raw[KEY + ["session", "truth"]], on=KEY, how="left", validate="one_to_one"
    )
    counts = raw.groupby("symbol").size()
    metadata = {
        "cutoff": END,
        "prices_start": str(raw["date"].min().date()),
        "benchmark_missing_sessions": int((~raw["date"].drop_duplicates().isin(benchmark["date"])).sum()),
        "membership_symbols": int(membership["symbol"].nunique()),
        "recorded_exits": int((membership["end"] <= calendar[-1]).sum()),
        "symbols_below_min_history": int((counts < MIN_HISTORY).sum()),
        "symbols_at_cutoff": int(raw["date"].eq(calendar[-1]).sum()),
        "eligible_rows": len(data),
        "oos_rows": len(predictions),
        "oos_dates": int(predictions["date"].nunique()),
        "oos_symbols": int(predictions["symbol"].nunique()),
        "features": len(features),
        "params": PARAMS,
        "folds": [
            {**asdict(fold), "train": model.trained_on, "oos_rows": len(block)}
            for fold, model, (_, block) in zip(
                folds, result.models, predictions.groupby("fold"), strict=True
            )
        ],
    }
    STUDY_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(STUDY_DIR / "oos.parquet", index=False)
    (STUDY_DIR / "replay.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    print(f"Wrote {len(predictions):,} OOS rows; no model files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Read-only historical data tree")
    replay(parser.parse_args().data_root.expanduser())
