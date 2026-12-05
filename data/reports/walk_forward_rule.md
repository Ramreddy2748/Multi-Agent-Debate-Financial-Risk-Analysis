# Walk-forward evaluation (ledger_walkforward.csv)

Each test date: learn from TRAIN companies on dates whose 60-day outcome was already known; score VAL + TEST companies on that date. Means over test dates.

| Variant | Test dates | Spearman ρ | Rank MAE (pts) | Accuracy | Macro F1 |
|---|---:|---:|---:|---:|---:|
| current | 6 | 0.723 | 16.57 | 0.516 | 0.440 |
| all | 6 | 0.825 | 13.30 | 0.699 | 0.705 |
| last_3m | 6 | 0.825 | 13.30 | 0.699 | 0.705 |
| last_2m | 6 | 0.825 | 13.28 | 0.699 | 0.705 |
| last_1m | 6 | 0.824 | 13.36 | 0.694 | 0.700 |

Diebold-Mariano (HLN-corrected, Newey-West lags 5): mean per-date gain (positive = better) and p-value.

| Comparison | Spearman ρ | Rank MAE | Accuracy | Macro F1 |
|---|---|---|---|---|
| all_vs_current | +0.102 (p=0.000) | +3.268 (p=0.000) | +0.182 (p=0.000) | +0.264 (p=0.000) |
| last_3m_vs_current | +0.102 (p=0.000) | +3.268 (p=0.000) | +0.182 (p=0.000) | +0.264 (p=0.000) |
| last_2m_vs_current | +0.102 (p=0.000) | +3.290 (p=0.000) | +0.182 (p=0.000) | +0.264 (p=0.000) |
| last_1m_vs_current | +0.101 (p=0.000) | +3.202 (p=0.000) | +0.178 (p=0.000) | +0.260 (p=0.000) |
| last_3m_vs_all | +0.000 (p=1.000) | +0.000 (p=1.000) | +0.000 (p=1.000) | +0.000 (p=1.000) |
| last_2m_vs_all | +0.000 (p=0.257) | +0.022 (p=0.257) | +0.000 (p=1.000) | +0.000 (p=1.000) |
| last_1m_vs_all | -0.000 (p=0.377) | -0.067 (p=0.094) | -0.004 (p=0.095) | -0.004 (p=0.111) |

## Per test date

| Test date | Known learning dates | Current ρ | All ρ | Last 3m ρ | Last 2m ρ | Last 1m ρ |
|---|---|---:|---:|---:|---:|---:|
| 2026-04-23 | 2026-01-15 → 2026-01-15 (1) | 0.687 | 0.813 | 0.813 | 0.813 | 0.813 |
| 2026-05-07 | 2026-01-15 → 2026-01-29 (2) | 0.744 | 0.846 | 0.846 | 0.846 | 0.846 |
| 2026-05-21 | 2026-01-15 → 2026-02-13 (3) | 0.746 | 0.834 | 0.834 | 0.834 | 0.834 |
| 2026-06-04 | 2026-01-15 → 2026-02-26 (4) | 0.749 | 0.850 | 0.850 | 0.850 | 0.845 |
| 2026-06-18 | 2026-01-15 → 2026-03-16 (5) | 0.722 | 0.832 | 0.832 | 0.832 | 0.835 |
| 2026-07-09 | 2026-01-15 → 2026-04-09 (7) | 0.691 | 0.773 | 0.773 | 0.775 | 0.773 |
