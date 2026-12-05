"""The current critic's combining rule: Bates-Granger weights + Fama-French 30/40/30 labels.

Replaces the hand-set weights (Fundamental 0.35, Market 0.25, Sentiment 0.15,
Macro 0.25) and the uncited 3.5 / 6.0 label cut-offs (docs sections 27.12, 27.14).

1. Weights. Bates & Granger (1969): each agent's weight is proportional to
   1 / MSE of its score against the realized risk percentile, measured on the
   TRAIN companies only (Stock & Watson 2004 use the same inverse-MSE rule).
   Missing agents are dropped and the remaining weights renormalized.
2. Score and label. The weighted average is ranked against the weighted averages
   of the training rows (mid-rank percentile). Score = 1 + 9 x percentile and
   label = 30/40/30 (Fama & French 1993), exactly the scheme of
   agents/market/labels.py and the self-improving critic.

The fitted numbers live in critic_weights.json next to this file. Refit with:
    python3 -m agents.learning.bates_granger fit
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from agents.market import labels as ff_labels

CONFIG_PATH = Path(__file__).with_name("critic_weights.json")

AGENT_NAMES = {
    "fundamental": "Fundamental Agent",
    "market": "Market + Volatility Agent",
    "sentiment": "Sentiment Agent",
    "macro": "Macro-Economic Agent",
}
NAME_TO_KEY = {name: key for key, name in AGENT_NAMES.items()}
NAME_TO_KEY["Market + Volatility + News Sentiment Agent"] = "market"

# The original hand-set weights, kept for comparison and as the ridge prior of the
# self-improving critic. Not used to score anything live.
HAND_WEIGHTS = {"fundamental": 0.35, "market": 0.25, "sentiment": 0.15, "macro": 0.25}

CITATIONS = [
    "Bates, J. M., & Granger, C. W. J. (1969). The combination of forecasts. "
    "Operational Research Quarterly, 20(4), 451-468.",
    "Stock, J. H., & Watson, M. W. (2004). Combination forecasts of output growth in a "
    "seven-country data set. Journal of Forecasting, 23(6), 405-430.",
    *ff_labels.CITATIONS[:1],
]


@lru_cache(maxsize=1)
def config() -> dict[str, Any]:
    """Fitted weights and reference distribution; equal weights if never fitted."""
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"method": "equal_weights_unfitted", "weights": {k: 0.25 for k in AGENT_NAMES}, "reference": []}


def weights() -> dict[str, float]:
    return dict(config()["weights"])


def weights_by_name() -> dict[str, float]:
    return {AGENT_NAMES[k]: v for k, v in weights().items()}


def weighted_average(scores: dict[str, float | None]) -> float | None:
    """Weighted mean of the agent scores that exist (keys: fundamental/market/...)."""
    w = weights()
    present = {k: v for k, v in scores.items() if v is not None and k in w}
    total = sum(w[k] for k in present)
    if not total:
        return None
    return sum(w[k] * v for k, v in present.items()) / total


def score_and_label(average: float) -> tuple[float, str, float | None]:
    """Map a weighted average to (score 1-10, label, percentile) with 30/40/30."""
    reference = config().get("reference") or []
    if not reference:  # unfitted: treat the average as a score on the 30/40/30 score scale
        score = round(max(1.0, min(10.0, average)), 2)
        return score, ff_labels.label_from_score(score), None
    pct = ff_labels.percentile(average, reference)
    score = round(1.0 + 9.0 * pct, 2)
    return score, ff_labels.label_from_percentile(pct), round(pct, 4)


def predict(scores: dict[str, float | None]) -> dict[str, Any] | None:
    average = weighted_average(scores)
    if average is None:
        return None
    score, label, pct = score_and_label(average)
    return {"weighted_average": round(average, 3), "percentile": pct, "score": score, "label": label}


def average_cutoffs() -> tuple[float, float] | None:
    """Weighted-average values at the 30th and 70th percentile of the reference."""
    reference = config().get("reference") or []
    if not reference:
        return None
    n = len(reference)
    return reference[min(n - 1, int(0.30 * n))], reference[min(n - 1, int(0.70 * n))]


def label_rule_text() -> str:
    cut = average_cutoffs()
    base = "Fama-French 30/40/30: rank among training companies; bottom 30% LOW, middle 40% MODERATE, top 30% HIGH"
    if cut:
        base += f" (weighted average <= {cut[0]:.2f} LOW, <= {cut[1]:.2f} MODERATE; score = 1 + 9 x percentile)"
    return base


def agent_label(key: str, score: float | None, claim_type: str | None = None) -> tuple[str, float] | None:
    """30/40/30 label of one agent's score among training companies' scores of that agent.

    Returns None when there is no reference, no score, or the output came from a different
    method (e.g. a rule fallback) than the model outputs the reference was built from.
    """
    ref = (config().get("agent_reference") or {}).get(key)
    if not ref or score is None:
        return None
    if claim_type is not None and ref.get("claim_types") and claim_type not in ref["claim_types"]:
        return None
    pct = ff_labels.percentile(float(score), ref["scores"])
    return ff_labels.label_from_percentile(pct), round(pct, 4)


def relabel_agent_output(output: dict[str, Any]) -> dict[str, Any]:
    """Give a Fundamental / Sentiment / Macro output a 30/40/30 label (in place).

    The score is unchanged; only the label moves from the agent's own rule (3.5 / 6.0, or
    the classifier's class) to its rank among training companies. The original label is
    kept as ``model_label``.
    """
    key = NAME_TO_KEY.get(str(output.get("agent", "")))
    if key not in {"fundamental", "sentiment", "macro"}:
        return output
    raw = output.get("risk_score")
    if raw is None:
        raw = output.get("macro_risk_score")
    try:
        score = float(raw) if raw is not None else None
    except (TypeError, ValueError):
        score = None
    result = agent_label(key, score, str(output.get("claim_type") or ""))
    if result is None:
        return output
    label, pct = result
    old = str(output.get("risk_label") or "")
    output.setdefault("model_label", old)
    output["risk_label"] = label
    output["risk_percentile"] = pct
    output["label_rule"] = "30/40/30 rank among training companies (Fama & French 1993)"
    if key == "fundamental":
        output["fundamental_risk_label"] = label
    if old and old != label:
        import re

        if output.get("overall_assessment"):
            output["overall_assessment"] = re.sub(rf"\b{old}\b", label, str(output["overall_assessment"]), count=1)
        # Evidence lines that quote the agent's own label would contradict the badge.
        pattern = re.compile(rf"\blabel {old}\b")
        output["evidence"] = [
            pattern.sub(f"label {label} (rank among training companies at the {pct:.0%} percentile; "
                        f"the model's own label was {old})", line, count=1) if isinstance(line, str) else line
            for line in output.get("evidence") or []
        ]
    return output


def by_name(agent_outputs: list[dict[str, Any]]) -> dict[str, float | None]:
    """Agent outputs -> {fundamental/market/sentiment/macro: score or None}."""
    scores: dict[str, float | None] = {k: None for k in AGENT_NAMES}
    for output in agent_outputs:
        key = NAME_TO_KEY.get(str(output.get("agent", "")))
        if key is None:
            continue
        raw = output.get("risk_score")
        if raw is None:
            raw = output.get("macro_risk_score")
        try:
            scores[key] = float(raw) if raw is not None else None
        except (TypeError, ValueError):
            scores[key] = None
    return scores
