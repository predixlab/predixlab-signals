# AlphaRank: signal dates and outcome coverage

Use the **same out-of-sample predictions** for both diagnostics. Do not score
historical dates with a model trained on later data. After a timing change,
rerun these commands on the original [walk-forward panel](model-training.md#alpharank-portfolio-model);
no model promotion or change to daily publication is required.

```bash
uv run predixlab-signals evaluate-alpha-rank --market us --horizon 10 --tag default
uv run predixlab-signals backtest-alpha-rank --market us --horizon 10 --tag default
```

## Ranking diagnostics

Each fold covers **all signal dates**, including the unlabelled tail. Rank the
whole daily cross-section by descending `alpha_score`, then ascending `symbol`.
Raw Top15 matches the default daily selection rule. The report also evaluates
K = 20, 50 and 100. The filtered alternative computes the `alpha_consensus`
percentile on the **full** day, requires a percentile of at least 0.55, positive
`ret_20` and positive `px_sma60`, then takes the highest scores among those
eligible. It is not a filter on an already truncated Top15.

Freeze the top and bottom lists before checking `alpha_fwd_return`. At horizon
10 the return runs from the close of session T+1 to the close of T+11. Missing
outcomes, including the last 11 signal sessions, do not cause replacements.

| Top-K field | Meaning |
| --- | --- |
| `rows`, `dates` | Selected name-days and dates with a selection, including unresolved picks |
| `evaluated_rows`, `evaluated_dates` | Selected name-days with a forward return and dates with at least one such pick |
| `unresolved_rows` | Selected name-days without a forward return; neither wins nor losses |
| `average_names` | Filtered selections per signal date, including days with no eligible names |
| `spread_vs_universe` | Mean of daily selected return minus the same day's full-universe mean |
| `spread_vs_bottom`, `spread_vs_bottom_dates` | Mean daily difference versus the fixed bottom list and number of paired dates |

Return averages and hit rates use observed picks and the labels needed for each
metric. Head diagnostics and Rank IC use completed outcomes only. Daily spreads
and their positive rates require observations on **both** sides. Compare
strategies on their common dates; a change in coverage is not a gain in alpha.
The model's `mean_excess_return` instead uses the clipped, median-relative
training label. Overlapping horizons are not independent portfolio returns.

JSON and HTML include raw and filtered diagnostics; the Top-K CSV contains raw
results. An unevaluable fold still reports its selections. Undefined metrics
are null in JSON, blank in CSV and `N/A` in HTML.

## Top12Drop1 portfolio

The [portfolio](evaluation-backtesting.md) decides at close T and trades at
close T+1. Its one-session return is recorded at close T+2. At T the newest
usable shadow return is therefore from the **T-2 signal**, not yesterday's
signal. The monthly target and trailing 20-session exposure both use only
returns settled through T. Replaying each candidate target also lags rolling
volatility by two sessions.

The first signal of each month checks for 252 settled shadow returns. If the
history is short, scaling waits until the next month. `--portfolio-start`
resets holdings, not the warmed regime, settled history or outstanding shadow
returns. `--start` only trims reported performance by return date.

The last two signal sessions can still have selections but do not produce
daily returns. `stock_return` remains missing without both exact closes.
For a missing individual quote on a dated portfolio return, the existing
fixed-slot convention still contributes zero for that slot without reallocating
its weight. This is separate from the ranking diagnostics above.
