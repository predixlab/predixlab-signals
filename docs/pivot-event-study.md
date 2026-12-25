# Offline Pivot event study

This is a fixed research protocol, not a production configuration, model
promotion or a new public event vocabulary. Compare **events** from uncapped
`select_picks`, not daily state buckets or an AlphaRank portfolio. A quiet day
is valid. Keep inputs, per-name results and models private.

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
