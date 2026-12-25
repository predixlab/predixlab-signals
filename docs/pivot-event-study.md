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
