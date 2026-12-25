# Offline Pivot event study

This is a fixed research protocol, not a production configuration, model
promotion or a new public event vocabulary. Compare **events** from uncapped
`select_picks`, not daily state buckets or an AlphaRank portfolio. A quiet day
is valid. Keep inputs, per-name results and models private.

## Reproduce

Use the [US input tree](data-contract.md) with enough history for all six
folds. Set `PREDIXLAB_TRAINING_DATA` to its read-only root. From the repository
root, with Python 3.12, uv and OpenMP:

```bash
uv sync --frozen --extra dev --extra job --python 3.12
export PIVOT_ARTIFACTS="$PWD/artifacts"
uv run --no-sync python -m predixlab_signals.research.replay --data-root "$PREDIXLAB_TRAINING_DATA"
uv run --no-sync python -m predixlab_signals.research.study
uv run --no-sync pytest -q tests/test_event_study.py tests/test_picks.py tests/test_turning_points.py
```

`artifacts/us/pivot_study/` contains the private `oos.parquet`, run metadata
in `replay.json`, and aggregate `results.json`. The second command after
`export` reuses the panel. Neither command loads a model, changes production
thresholds, registers an event or publishes anything. The optional detectors
are in [candidates.py](../src/predixlab_signals/research/candidates.py);
[study.py](../src/predixlab_signals/research/study.py) owns the outcome
windows and comparisons. Rates and differences in JSON are fractions.

For a separate audit against the trusted, pre-fix main revision, use the
**same** panel. Extract only the original source to a fresh scratch directory;
do not switch branches, install packages from it or use a historical model:

```bash
mkdir -p artifacts/us/pivot_study/original
git archive f76075f56b7e0c35a25d85fa14c3065c39830e81 src/predixlab_signals |
  tar -xf - -C artifacts/us/pivot_study/original
PYTHONPATH=artifacts/us/pivot_study/original/src uv run --no-sync python - <<'PY'
from pathlib import Path
import pandas as pd
from predixlab_signals.signals import picks

p = Path("artifacts/us/pivot_study")
assert Path(picks.__file__).resolve().is_relative_to((p / "original").resolve())
events = picks.select_picks(pd.read_parquet(p / "oos.parquet"))
events[["symbol", "date", "event"]].to_parquet(p / "original.parquet", index=False)
PY
uv run --no-sync python -m predixlab_signals.research.study --original artifacts/us/pivot_study/original.parquet
```

`original_to_causal` counts changed keys before censoring. `original` in the
turn tables is evaluated on exactly the same support as `baseline` and is
never used in fitting, alert generation or peer selection.

## Locked replay

- US, H=10, through 2026-11-27. Use the supplied calendar, historical member
  spans and normalized prices. Require 400 consecutive raw sessions as of
  each row, including pre-membership warm-up. A missing forward session
  invalidates the target, not the prediction. Recenter the training targets
  on eligible observations. No final fit or pickle.
- Six rolling 36-month fits of the seven default neutral Pivot heads, six
  validation months, 12 test months, default purge/embargo with an additional
  check in actual trading sessions. Cap each head at 160 trees, deterministic
  column-wise training on six threads. Use the default non-market features.
  This is a bounded reconstruction, not production weights or a live run.
- Extract on the continuous stitched OOS panel, never reset at a test boundary.
  Fold 1 warms the gates. Fit the second stage **once**, using folds 2 and 3
  only. Check folds 4 and 5 separately. Reserve fold 6 (2025-11-27 through
  2026-11-27) for the last comparison, without threshold search or refits of
  the confirmation model. Existing rules and prior research may already have
  seen this history; this is not a claim of a previously untouched market.
- Require 60 consecutive scored member sessions for comparisons. Censor
  outcome windows at fold boundaries and gaps. Never treat unknowns as
  failures. Measure the old full-panel replay separately, on identical
  scores; eliminating future vetoes is **not** a candidate gain.

The event input is limited to current bars, states, scores and causal ATR
scale. Like backfill, this keeps full OOS gate history. Daily scoring instead
rescores a trailing panel (default 250 sessions) with one installed model and
reconstructs ATR from those bars. Prefix invariance does not imply invariance
to moving the **start** of the panel. To check this distinction, compare
`select_picks` on each prefix ending at the middle session of folds 4-6
(zero-based `len(dates) // 2`) against the full output through that date,
then compare only the last date with its trailing 250 sessions excluding
`atr_pct_label`. The latter is a sensitivity check, not live picks.

`evaluate` measures persistent actions against pivots, and its probability
report uses the absolute barrier. The default neutral `p_up` head actually
targets beating the cross-sectional median. `audit.heads` shows both
targets and the two bounded hold heads separately. Publication confidence
is the within-day percentile of absolute score, not a probability of a hit.

## Turns

Use the independent 3-ATR ZigZag on price history **through the cutoff**,
not a fixed-horizon assumption about its confirmation. End fitting labels
five sessions before the next phase. Exclude the unresolved leg after the
last confirmed extreme and trim three sessions at both edges of each
continuous evaluation block. Match only inside this common support:
chronological first eligible one-to-one pairs by symbol, side and fold,
within three exchange sessions either way. Count each real pivot once.
Report precision together with unique recall, unmatched calls, duplicate
proximity hits and signed/absolute latency. Positive latency is late.
Confirmation probabilities target proximity, not the one-to-one assignment.

Compare `BUY_TURN` and `SELL_TURN` separately. Show `BOTTOM_TURN` and
`TOP_TURN` separately as non-actionable references. On the union of the
corresponding confirmed and reference events, compare:

1. A price rule: a 20-session extreme in the last four bars and at least
   one ATR of recovery from that recent extreme.
2. One standardized L2 logistic model per side (C=1) for proximity to a
   resolved pivot. Use the existing confirmation flag, recent price
   geometry, directional moves, bar location, volume, breadth and current
   head evidence. Freeze a cutoff matching the **aggregate fitting-period**
   count of confirmations on that side, not a daily quota.
3. Add-only: keep every confirmation and promote references at probability
   0.75 or above. No historical rewriting or future cooldown veto.

Compare probability quality to fitting-period rates by confirmation status.
Call a side promising only if neither precision nor unique recall falls,
at least one improves, and mean absolute latency worsens by at most 0.25
sessions in the last fold and at least one earlier check.

## Breakouts and independent hypotheses

All conditions are known at the close. New events require no identical raw
trigger in the preceding five sessions. They never suppress existing events.
Controls are other names on that date meeting the simpler setup, excluding
qualifying signals. The setup for `TREND_BUY` is a close above the prior
60-session high; for `BASE_BREAKOUT` it is a high above the prior 20-session
high. Neither is a ZigZag call.

| Research event | Simpler setup | Additional evidence |
| --- | --- | --- |
| `STRESS_RESISTANCE` | Positive return on a day with at most 20% advancers (at least 100 names) | Prior 20-session return rank at least 75%; close in upper third |
| `GAP_ACCEPTANCE` | Open at least one prior ATR above prior close and low above prior close | Close at or above open and in upper 30%; volume at least 1.5 times prior 20-session mean |
| `BREAK_FAILURE` | Yesterday closed above the preceding 20-session high; today closed down | Close back below that breakout level, in lower third, volume at least its prior 20-session mean |

For upside events the primary outcome is the difference in net returns
versus the same-day setup. For the failure warning it is the difference in
the frequency of a low at least 5% below entry. Use next-session open through
the tenth close, charging 10 bp per leg on returns. Report matched samples,
dates, tail risk and results without another Pivot event within three sessions
(retrospective novelty only). Require at least 30 matched dates and a favorable
spread in the last fold and at least one earlier check for further study.
Overlapping horizons, correlated symbols, data revisions and missing exits
limit inference. These are event outcomes, not executable portfolio returns.
The peer mean is computed per date, then weighted by the number of matched
events that day. Missing peer dates do not enter the difference; raw outcomes
still include them. `novel` removes both signals and peers near any of the
six published event types. Never use this future-dependent subset as a gate.

For a separate trade-engine diagnostic, attach the uncapped `event` by
`(symbol, date)` to the full replay as `turn_action` (otherwise `NONE`).
Pass each check fold separately to `backtest.engine.run_backtest` with
`BacktestConfig(entry_actions=("BUY_TURN",), exit_actions=("SELL_TURN",),
action_column="turn_action")`. This is the 15-session setting before the
portfolio slot cap; it checks stops on the entry bar, assumes an opposing
close can be traded at that close and truncates timeouts at the fold end.
Do not substitute its win rate for turn precision or fixed-window outcomes.

## Follow-up after the first comparison

These diagnostics do not change the three hypotheses, thresholds, fitting
periods or outcomes above. **This is not another blind test.**

- For logistic reselection, freeze the one-to-one matches and count newly
  covered and lost `(symbol, pivot session)` keys. Resample the same
  non-overlapping 20-session blocks (retain the shorter last block) for
  both rules, keeping each day's entire cross-section. Recompute precision
  by signal date and recall by extreme date in 5,000 paired draws (seed 7).
  The 2.5th and 97.5th percentiles of the differences describe date-cluster
  sensitivity, not uncertainty in refitting, universe selection or prior tuning.
- One new use case: `RANGE_SURGE` warns about movement in **either** direction.
  Compare the existing OOS `exp_amplitude_pct` to plain Wilder 14-session
  `atr_pct`. For each measure independently require a strict break above
  its own previous 120-session 90th percentile and no such break in the
  preceding ten sessions. Use uninterrupted scored history, including prior
  folds, and no refit. The first possible alert is observation 131.
- The next ten sessions' high-low span divided by today's close must reach
  **both** 10% and 1.5 times the median of the past 120 completed ten-bar
  spans (each relative to the preceding close). Report the absolute hurdle
  separately. Discard incomplete outcomes at gaps and fold ends. No trade
  or direction is implied.
- Report coverage and hits for both rules and separately count alerts with
  no overlapping forecast from the other rule (within nine sessions either
  way, retrospective only). For a like-risk comparison exclude same-day
  common alerts. Within a date pair model-only and ATR-only alerts in
  ascending current ATR percentage, breaking ties by symbol. Pair when
  the higher ATR is at most 1.10 times the lower; otherwise advance the
  lower. Do not reuse names or substitute for censored pairs. Require a
  higher matched joint hit rate on at least 30 paired dates in the last
  period and one earlier period to warrant further investigation.
