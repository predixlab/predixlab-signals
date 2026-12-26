from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from predixlab_signals import alpha_rank_evaluation
from predixlab_signals.alpha_rank_evaluation import (
    build_alpha_rank_evaluation,
    evaluate_alpha_rank_predictions,
)
from predixlab_signals.config import Paths


def _predictions() -> pd.DataFrame:
    rows = []
    for fold, start in (
        (1, "2024-01-02"),
        (2, "2025-01-02"),
    ):
        for date in pd.bdate_range(start, periods=5):
            for rank in range(120):
                realized_rank = (120 - rank) / 120.0
                rows.append(
                    {
                        "fold": fold,
                        "date": date,
                        "symbol": f"S{rank:03d}",
                        "alpha_fwd_return": realized_rank / 10.0 - 0.05,
                        "alpha_excess_return": realized_rank / 10.0 - 0.05,
                        "alpha_return_rank": realized_rank,
                        "alpha_top20": float(realized_rank >= 0.80),
                        "return_hat": realized_rank / 10.0 - 0.05,
                        "rank_hat": realized_rank,
                        "p_top": realized_rank,
                        "alpha_score": realized_rank,
                        "alpha_score_36m": realized_rank,
                        "alpha_score_60m": realized_rank,
                        "alpha_score_96m": realized_rank,
                    }
                )
    return pd.DataFrame(rows)


def test_alpha_rank_fold_evaluation_detects_perfect_ranking():
    report = evaluate_alpha_rank_predictions(_predictions())
    assert len(report["folds"]) == 2
    for fold in report["folds"]:
        assert fold["rank_ic"]["alpha_score"]["mean"] == 1.0
        top20 = next(
            row for row in fold["topk"] if row["top_k"] == 20
        )
        assert top20["top20_precision"] == 1.0
        assert top20["spread_vs_universe"] > 0
        assert top20["spread_vs_bottom"] > 0
        assert np.isfinite(fold["universe"]["top20_auc"])


def _signals() -> pd.DataFrame:
    frame = _predictions().iloc[:360].copy()
    frame["alpha_consensus"] = frame["alpha_score"]
    frame["ret_20"] = 0.10
    frame["px_sma60"] = 0.05
    return frame


def test_topk_selects_before_resolving_labels_and_never_refills():
    frame = _signals()
    first, second, third = frame["date"].unique()
    missing = (
        (frame["symbol"] == "S000")
        | ((frame["date"] == second) & (frame["symbol"] < "S020"))
        | (frame["date"] == third)
    )
    frame.loc[missing, "alpha_fwd_return"] = np.nan
    frame.loc[frame["symbol"] == "S001", "alpha_return_rank"] = np.nan
    fold = evaluate_alpha_rank_predictions(frame)["folds"][0]
    assert fold["period"]["end"] == str(third.date())
    assert fold["universe"]["rows"] == 219
    assert fold["rank_ic"]["alpha_score"]["dates"] == 2
    observed = frame.loc[(frame["date"] == first) & (frame["symbol"] < "S020")]
    for key in ("topk", "filtered_topk"):
        top = next(row for row in fold[key] if row["top_k"] == 20)
        assert top["rows"] == 60
        assert top["evaluated_rows"] == 19
        assert top["unresolved_rows"] == 41
        assert (top["dates"], top["evaluated_dates"]) == (3, 1)
        assert top["mean_forward_return"] == pytest.approx(
            observed["alpha_fwd_return"].mean()
        )
        assert top["mean_excess_return"] == pytest.approx(top["mean_forward_return"])
        assert top["win_rate"] == top["beat_median_rate"] == 1.0
        assert top["top20_precision"] == 1.0
        assert top["top20_base_rate"] == pytest.approx(
            frame.loc[~missing, "alpha_top20"].mean()
        )
        assert top["spread_vs_universe_positive_rate"] == 1.0
        assert top["spread_vs_bottom_positive_rate"] == 1.0


def test_consensus_denominator_includes_unresolved_names_and_counts_idle_days():
    frame = _signals()
    frame["ret_20"] = -0.01
    first = frame["date"] == frame["date"].min()
    # S054 is exactly at 66/120. Removing S119 beforehand makes it 65/119.
    frame.loc[first & (frame["symbol"] == "S054"), "ret_20"] = 0.01
    frame.loc[first & (frame["symbol"] == "S119"), "alpha_fwd_return"] = np.nan
    fold = evaluate_alpha_rank_predictions(frame)["folds"][0]
    top = fold["filtered_topk"][0]
    assert top["rows"] == top["evaluated_rows"] == 1
    assert top["average_names"] == pytest.approx(1 / 3)
    assert top["spread_vs_universe_positive_rate"] == 1.0


def test_bottom_comparison_uses_only_paired_dates_without_replacing_names():
    frame = _signals()
    frame.loc[frame["symbol"] >= "S100", "alpha_fwd_return"] = np.nan
    fold = evaluate_alpha_rank_predictions(frame)["folds"][0]
    top = next(row for row in fold["topk"] if row["top_k"] == 20)
    assert top["evaluated_dates"] == 3
    assert top["spread_vs_bottom_dates"] == 0
    assert np.isnan(top["spread_vs_bottom"])
    assert np.isnan(top["spread_vs_bottom_positive_rate"])


def test_unresolved_fold_keeps_signal_coverage_without_reporting_losses(
    tmp_path, monkeypatch
):
    frame = _signals().convert_dtypes()
    frame["alpha_fwd_return"] = pd.Series(pd.NA, index=frame.index, dtype="Float64")
    paths = Paths(artifacts=tmp_path)
    root = paths.report_dir("us")
    root.mkdir(parents=True)
    panel = root / "predictions.parquet"
    frame.to_parquet(panel)
    monkeypatch.setattr(alpha_rank_evaluation, "PATHS", paths)
    monkeypatch.setattr(
        alpha_rank_evaluation, "alpha_rank_walkforward_path", lambda *args: panel
    )

    result = build_alpha_rank_evaluation()
    fold = json.loads(result.json_path.read_text())["folds"][0]
    assert fold["universe"]["top20_brier"] is None
    assert fold["rank_ic"]["alpha_score"]["mean"] is None
    for rows in (fold["topk"], fold["filtered_topk"]):
        top = next(row for row in rows if row["top_k"] == 15)
        assert top["rows"] == top["unresolved_rows"] == 45
        assert top["evaluated_rows"] == top["evaluated_dates"] == 0
        assert top["win_rate"] is top["beat_median_rate"] is None
        assert top["top20_precision"] is None
        assert top["spread_vs_universe_positive_rate"] is None
    csv = pd.read_csv(result.topk_path).set_index("top_k")
    assert csv.loc[15, "unresolved_rows"] == 45
    html = result.html_path.read_text()
    assert "Unresolved" in html and "Evaluated" in html
    assert "N/A" in html and "nan%" not in html
