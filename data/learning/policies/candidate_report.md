# Self-improving critic: candidate v2

Target: `forward_60d_vol_and_drawdown_v1` (forward 60-day realized volatility + max drawdown percentile).
Fitted on 1388 train company-dates (2026-01-15, 2026-02-13, 2026-03-16, 2026-04-09); ridge 0.0.

## Weights

| Agent | Current | Learned |
|---|---:|---:|
| Fundamental Agent | 0.35 | 0.00 |
| Market + Volatility Agent | 0.25 | 0.99 |
| Sentiment Agent | 0.15 | 0.01 |
| Macro-Economic Agent | 0.25 | 0.00 |

## Validation (val companies, learning dates)

| Metric | Current | Learned | Δ | 95% CI of Δ |
|---|---:|---:|---:|---|
| spearman | 0.6477 | 0.7787 | 0.131 | [0.0642, 0.2048] |
| rank_mae_pts | 19.23 | 14.88 | -4.35 | [-6.5, -2.18] |
| accuracy | 0.475 | 0.6656 | 0.1906 |  |
| macro_f1 | 0.4101 | 0.6709 | 0.2608 | [0.1859, 0.3336] |

Review rule (validation) flags 20% of cases. Label accuracy: 59% flagged vs 68% unflagged; rank error 17.38 vs 14.26 pts.

Review rule (test) flags 21% of cases. Label accuracy: 50% flagged vs 61% unflagged; rank error 16.95 vs 12.28 pts.

**Gate: PASSED**: Spearman gain CI excludes 0 and macro-F1 holds

## Test report (test companies at 2026-07-09; never used for fitting or the gate)

| Metric | Current | Learned | 95% CI of Δ |
|---|---:|---:|---|
| spearman | 0.7209 | 0.8278 | [-0.0058, 0.234] |
| rank_mae_pts | 15.58 | 13.27 | [-5.69, 1.25] |
| accuracy | 0.5067 | 0.5867 |  |
| macro_f1 | 0.3814 | 0.5798 | [0.0622, 0.3203] |

rank_mae_pts: mean |rank of score − realized percentile| in percentile points (lower is better).
