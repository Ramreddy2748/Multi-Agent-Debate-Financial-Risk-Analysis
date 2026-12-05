# Walk-forward evaluation (ledger_walkforward_mistral.csv)

Each test date: learn from TRAIN companies on dates whose 60-day outcome was already known; score VAL + TEST companies on that date. Means over test dates.

| Variant | Test dates | Spearman ρ | Rank MAE (pts) | Accuracy | Macro F1 |
|---|---:|---:|---:|---:|---:|
| current | 6 | 0.670 | 18.39 | 0.469 | 0.381 |
| all | 6 | 0.818 | 13.59 | 0.623 | 0.616 |
| last_3m | 6 | 0.818 | 13.59 | 0.623 | 0.616 |
| last_2m | 6 | 0.817 | 13.63 | 0.634 | 0.629 |
| last_1m | 6 | 0.816 | 13.72 | 0.644 | 0.640 |

Diebold-Mariano (HLN-corrected, Newey-West lags 5): mean per-date gain (positive = better) and p-value.

| Comparison | Spearman ρ | Rank MAE | Accuracy | Macro F1 |
|---|---|---|---|---|
| all_vs_current | +0.148 (p=0.000) | +4.805 (p=0.000) | +0.154 (p=0.000) | +0.235 (p=0.000) |
| last_3m_vs_current | +0.148 (p=0.000) | +4.805 (p=0.000) | +0.154 (p=0.000) | +0.235 (p=0.000) |
| last_2m_vs_current | +0.147 (p=0.000) | +4.763 (p=0.000) | +0.165 (p=0.000) | +0.249 (p=0.000) |
| last_1m_vs_current | +0.146 (p=0.000) | +4.675 (p=0.000) | +0.175 (p=0.000) | +0.260 (p=0.000) |
| last_3m_vs_all | +0.000 (p=1.000) | +0.000 (p=1.000) | +0.000 (p=1.000) | +0.000 (p=1.000) |
| last_2m_vs_all | -0.001 (p=0.257) | -0.042 (p=0.257) | +0.011 (p=0.257) | +0.013 (p=0.257) |
| last_1m_vs_all | -0.002 (p=0.243) | -0.130 (p=0.104) | +0.020 (p=0.121) | +0.024 (p=0.121) |

## Per test date

| Test date | Known learning dates | Current ρ | All ρ | Last 3m ρ | Last 2m ρ | Last 1m ρ |
|---|---|---:|---:|---:|---:|---:|
| 2026-04-23 | 2026-01-15 → 2026-01-15 (1) | 0.642 | 0.803 | 0.803 | 0.803 | 0.803 |
| 2026-05-07 | 2026-01-15 → 2026-01-29 (2) | 0.697 | 0.831 | 0.831 | 0.831 | 0.831 |
| 2026-05-21 | 2026-01-15 → 2026-02-13 (3) | 0.689 | 0.831 | 0.831 | 0.831 | 0.831 |
| 2026-06-04 | 2026-01-15 → 2026-02-26 (4) | 0.692 | 0.854 | 0.854 | 0.854 | 0.853 |
| 2026-06-18 | 2026-01-15 → 2026-03-16 (5) | 0.667 | 0.828 | 0.828 | 0.828 | 0.830 |
| 2026-07-09 | 2026-01-15 → 2026-04-09 (7) | 0.632 | 0.760 | 0.760 | 0.756 | 0.751 |
