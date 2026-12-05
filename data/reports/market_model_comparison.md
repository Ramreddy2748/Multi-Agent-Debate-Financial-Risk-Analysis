# Market model comparison (Fama-French 30/40/30 labels)

Generated `2026-12-01T08:27:13.668464+00:00` · split fingerprint `94f2aef15b1a15c1`

LOW <= 30th percentile < MODERATE <= 70th percentile < HIGH, of forward 60-day realized volatility among training companies on the same date. 95% bootstrap intervals in brackets.

## test

| Model | n | Valid output | Accuracy | Macro F1 | Percentile MAE (pts) | Spearman ρ |
|---|---:|---:|---|---|---|---|
| Rule baseline | 75 | — | 0.707 [0.600, 0.800] | 0.710 [0.607, 0.805] | 12.8 [10.5, 15.3] | 0.841 [0.736, 0.898] |
| Past 60-day volatility | 75 | — | 0.733 [0.627, 0.840] | 0.734 [0.630, 0.831] | 10.1 [8.3, 12.0] | 0.900 [0.838, 0.936] |
| Always MODERATE | 75 | — | 0.320 | 0.162 | 27.0 | nan |
| Qwen 1.5B QLoRA | 75 | 1.000 | 0.733 [0.640, 0.840] | 0.729 [0.628, 0.836] | 13.0 [10.6, 15.5] | 0.889 [0.819, 0.928] |
| Phi-4-mini QLoRA | 75 | 1.000 | 0.760 [0.653, 0.867] | 0.760 [0.655, 0.854] | 13.5 [11.1, 15.9] | 0.887 [0.813, 0.931] |
| Mistral 7B QLoRA | 74 | 0.987 | 0.595 [0.486, 0.716] | 0.561 [0.448, 0.671] | 14.9 [12.3, 17.7] | 0.924 [0.868, 0.952] |

## test_same_period

| Model | n | Valid output | Accuracy | Macro F1 | Percentile MAE (pts) | Spearman ρ |
|---|---:|---:|---|---|---|---|
| Rule baseline | 225 | — | 0.644 [0.587, 0.702] | 0.652 [0.594, 0.709] | 12.8 [11.5, 14.2] | 0.837 [0.791, 0.872] |
| Past 60-day volatility | 225 | — | 0.653 [0.591, 0.716] | 0.662 [0.600, 0.722] | 11.1 [9.8, 12.4] | 0.877 [0.833, 0.909] |
| Always MODERATE | 225 | — | 0.382 | 0.184 | 25.4 | nan |
| Qwen 1.5B QLoRA | 225 | 1.000 | 0.649 [0.582, 0.716] | 0.646 [0.582, 0.706] | 13.3 [11.7, 15.0] | 0.858 [0.808, 0.893] |
| Phi-4-mini QLoRA | 225 | 1.000 | 0.658 [0.596, 0.724] | 0.661 [0.599, 0.722] | 12.1 [10.6, 13.7] | 0.863 [0.812, 0.900] |
| Mistral 7B QLoRA | 225 | 1.000 | 0.671 [0.600, 0.733] | 0.675 [0.604, 0.736] | 12.0 [10.8, 13.5] | 0.882 [0.843, 0.911] |

## Sources

- Fama, E. F., & French, K. R. (1993). Common risk factors in the returns on stocks and bonds. Journal of Financial Economics, 33(1), 3-56.
- Ang, A., Hodrick, R. J., Xing, Y., & Zhang, X. (2006). The cross-section of volatility and expected returns. Journal of Finance, 61(1), 259-299.
- Andersen, T. G., Bollerslev, T., Diebold, F. X., & Labys, P. (2003). Modeling and forecasting realized volatility. Econometrica, 71(2), 579-625.
