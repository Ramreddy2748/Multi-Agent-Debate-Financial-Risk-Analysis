"""Market risk label scheme: LOW / MODERATE / HIGH by Fama-French 30/40/30 breakpoints.

Definition (scheme ``ff_30_40_30_v2``)
--------------------------------------
1. Truth is a company's realized volatility over the next 60 trading days
   (Andersen, Bollerslev, Diebold & Labys, 2003, Econometrica 71(2)).
2. The company is ranked against the reference universe (training companies on
   the same as-of date): ``percentile`` in [0, 1]. Cross-sectional sorting on
   volatility follows Ang, Hodrick, Xing & Zhang (2006), Journal of Finance 61(1).
3. Breakpoints at the 30th and 70th percentiles, computed from the reference
   universe only, as in Fama & French (1993), Journal of Financial Economics 33(1):
       LOW       = bottom 30%   (percentile <= 0.30)
       MODERATE  = middle 40%   (0.30 < percentile <= 0.70)
       HIGH      = top 30%      (percentile > 0.70)
4. The 1-10 score is a straight linear rescaling of the percentile,
   ``score = 1 + 9 * percentile``, so it adds no extra assumptions. The same
   breakpoints in score units are 3.7 and 7.3.

Why quantiles and not fixed volatility cut-offs: the forward-volatility
distribution has no natural three clusters (a 3-component mixture gives
unstable boundaries across dates), so a standard, cited quantile rule is used.

The previous scheme (``v1``: terciles plus a piecewise 1-10 map built to hit the
uncited 3.5 / 6.0 thresholds) is kept only to convert predictions from adapters
trained on it.
"""

from __future__ import annotations

import bisect

SCHEME = "ff_30_40_30_v2"
LOW_MAX_PCT = 0.30
HIGH_MIN_PCT = 0.70
LABELS = ("LOW", "MODERATE", "HIGH")
CITATIONS = [
    "Fama, E. F., & French, K. R. (1993). Common risk factors in the returns on stocks and bonds. "
    "Journal of Financial Economics, 33(1), 3-56.",
    "Ang, A., Hodrick, R. J., Xing, Y., & Zhang, X. (2006). The cross-section of volatility and expected "
    "returns. Journal of Finance, 61(1), 259-299.",
    "Andersen, T. G., Bollerslev, T., Diebold, F. X., & Labys, P. (2003). Modeling and forecasting realized "
    "volatility. Econometrica, 71(2), 579-625.",
]


def percentile(value: float, sorted_reference: list[float]) -> float:
    """Mid-rank percentile of ``value`` within an ascending reference list, in [0, 1]."""
    n = len(sorted_reference)
    if n == 0:
        raise ValueError("empty reference universe")
    lo = bisect.bisect_left(sorted_reference, value)
    hi = bisect.bisect_right(sorted_reference, value)
    return ((lo + hi) / 2) / n


def label_from_percentile(pct: float) -> str:
    if pct <= LOW_MAX_PCT:
        return "LOW"
    if pct <= HIGH_MIN_PCT:
        return "MODERATE"
    return "HIGH"


def score_from_percentile(pct: float) -> float:
    return round(1.0 + 9.0 * min(max(pct, 0.0), 1.0), 2)


def percentile_from_score(score: float) -> float:
    return min(max((float(score) - 1.0) / 9.0, 0.0), 1.0)


def label_from_score(score: float) -> str:
    """Label for a score on the v2 scale (breakpoints 3.7 and 7.3).

    Rounded before comparing so that exact breakpoint scores (3.7 -> 0.30) are
    not flipped by floating-point error (3.7 - 1) / 9 = 0.30000000000000004.
    """
    return label_from_percentile(round(percentile_from_score(score), 9))


def v1_percentile_from_score(score: float) -> float:
    """Exact inverse of the legacy v1 piecewise map (1/3 -> 3.5, 2/3 -> 6.0).

    Used to convert predictions from adapters trained on v1 targets. The map is
    strictly increasing, so ranking information is preserved exactly.
    """
    s = min(max(float(score), 1.0), 10.0)
    if s <= 3.5:
        return (s - 1.0) / 2.5 / 3.0
    if s <= 6.0:
        return 1.0 / 3.0 + (s - 3.5) / 2.5 / 3.0
    return 2.0 / 3.0 + (s - 6.0) / 4.0 / 3.0
