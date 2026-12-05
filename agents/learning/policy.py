"""Self-improving critic policy: learn from outcomes, gate, human approval.

Current critic ("baseline"): Bates-Granger inverse-MSE weights on raw agent
scores, score = 1 + 9 x percentile, labels 30/40/30 (agents/orchestrator/critic_rule.py).
Until 2026-12-04 it used hand weights 35/25/15/25 and labels at 3.5 / 6.0; the
v1 and v2 reports were measured against that older rule.

Learned policy, fitted on TRAIN companies of the canonical holdout only:

1. Calibration. For each agent, isotonic regression (monotone increasing) from its
   raw 1-10 score to the realized-risk percentile. A higher agent score may
   never mean lower risk; an agent with no signal becomes a flat line (~0.5).
2. Weights. Non-negative weights summing to 1 that minimize squared error of the
   weighted calibrated percentile, shrunk toward the baseline weights with a
   ridge penalty chosen by 5-fold cross-validation grouped by company.
   Missing agents are dropped and the rest renormalized, exactly as in the app.
3. Label. The prediction is mapped to its quantile among training predictions,
   then labelled with Fama-French 30/40/30 (agents/market/labels.py); score =
   1 + 9 x quantile.
4. Review rule (selective classification: defer to a human where the model is
   least likely to be right; Chow 1970, IEEE Trans. Inf. Theory 16(1);
   Geifman & El-Yaniv 2017, NeurIPS). On training rows, the prediction
   quantile is cut into 20 equal bins and each bin's label hit rate is
   estimated (Laplace-smoothed). The 4 bins with the lowest hit rate (~20% of
   training cases, typically near the 30/70 label boundaries) are flagged.
   Review is also required when fewer than 3 agents scored or the agents that
   scored carry less than half of the learned weight. Validation reports
   whether flagged cases really are less accurate.

   (v1 flagged large weighted disagreement between agents. With one dominant
   agent that measured how extreme the score was, so it flagged the easiest
   cases; validation showed flagged rank error 7.8 pts vs 16.3 unflagged.)

Gate (validation companies, learning dates, never test): the candidate passes
when the 95% bootstrap CI (resampling companies) of its Spearman gain over the
baseline is above 0 and macro-F1 does not drop by more than 0.02. Passing only
makes it a *candidate*; ``promote`` (a human decision) makes it active.

Usage:
    python3 -m agents.learning.policy learn      # write candidate + report
    python3 -m agents.learning.policy status
    python3 -m agents.learning.policy promote --yes
    python3 -m agents.learning.policy rollback --yes
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agents.learning.ledger import AGENTS, LEARNING_DIR, LEDGER_PATH, TARGET, TEST_DATE, read_ledger

POLICY_DIR = LEARNING_DIR / "policies"
CANDIDATE_PATH = POLICY_DIR / "candidate.json"
ACTIVE_PATH = POLICY_DIR / "active.json"
HISTORY_DIR = POLICY_DIR / "history"
REPORT_PATH = POLICY_DIR / "candidate_report.md"

# Ridge prior for learning: the original hand weights, kept unchanged so v1 and v2
# stay reproducible. The current critic itself now uses Bates-Granger weights
# (baseline_predict / agents/orchestrator/critic_rule.py).
BASELINE_WEIGHTS = {"fundamental": 0.35, "market": 0.25, "sentiment": 0.15, "macro": 0.25}
AGENT_KEY = {name: key for key, name in AGENTS.items()}
# Older saved reports used this name for the market agent.
AGENT_KEY["Market + Volatility + News Sentiment Agent"] = "market"
RIDGE_GRID = (0.0, 0.003, 0.03, 0.3)
REVIEW_BINS = 20          # equal-width bins of the prediction quantile
REVIEW_FLAG_BINS = 4      # lowest-hit-rate bins flagged (~20% of training cases)
MIN_WEIGHT_PRESENT = 0.5  # agents that scored must carry at least this share of learned weight
GATE_F1_TOLERANCE = 0.02
BOOTSTRAP = 1000
SEED = 42


# ── small numeric helpers (numpy only where it pays) ────────────────────────

def _num(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _baseline_label(score: float) -> str:
    """Label of the current critic's score (1 + 9 x percentile): 30/40/30 = 3.7 / 7.3."""
    from agents.market.labels import label_from_score

    return label_from_score(score)


def _current_weights() -> dict[str, float]:
    from agents.orchestrator import critic_rule

    return critic_rule.weights()


def _bin_of(quantile: float, bins: int) -> int:
    return min(int(quantile * bins), bins - 1)


def _interp(x: float, xs: list[float], ys: list[float]) -> float:
    import numpy as np

    return float(np.interp(x, xs, ys))


# ── policy application (used by the app) ───────────────────────────────────

def baseline_predict(scores: dict[str, float | None]) -> float | None:
    """The current critic's score: Bates-Granger weights, then 1 + 9 x percentile
    (agents/orchestrator/critic_rule.py). Same numbers the app shows as the old rule."""
    from agents.orchestrator import critic_rule

    pred = critic_rule.predict(scores)
    return pred["score"] if pred else None


def calibrated(policy: dict[str, Any], key: str, score: float | None) -> float | None:
    if score is None:
        return None
    knots = policy["calibration"][key]
    return _interp(score, knots["x"], knots["y"])


def _weighted(policy: dict[str, Any], cal: dict[str, float | None]) -> tuple[float | None, float]:
    weights = policy["weights"]
    avail = {k: v for k, v in cal.items() if v is not None and weights.get(k, 0) > 0}
    total = sum(weights[k] for k in avail)
    if not total:
        return None, 0.0
    mean = sum(weights[k] * v for k, v in avail.items()) / total
    spread = math.sqrt(sum(weights[k] * (v - mean) ** 2 for k, v in avail.items()) / total)
    return mean, spread


def predict(policy: dict[str, Any], scores: dict[str, float | None]) -> dict[str, Any] | None:
    from agents.market.labels import label_from_percentile, score_from_percentile

    cal = {k: calibrated(policy, k, scores.get(k)) for k in AGENTS}
    raw, spread = _weighted(policy, cal)
    if raw is None:
        return None
    quantile = min(max(_interp(raw, policy["prediction_quantiles"], policy["quantile_levels"]), 0.0), 1.0)
    available = sum(v is not None for v in scores.values())
    present_weight = sum(policy["weights"].get(k, 0) for k, v in scores.items() if v is not None)
    label = label_from_percentile(quantile)
    reasons = []
    confidence = None
    review = policy.get("review")
    if review:
        b = _bin_of(quantile, len(review["hit_rate"]))
        confidence = review["hit_rate"][b]
        if review["flagged"][b]:
            reasons.append(f"label {label} is historically right only {confidence:.0%} of the time at this risk level "
                           f"(among the {REVIEW_FLAG_BINS * 100 // REVIEW_BINS}% least reliable cases in training)")
    if available < 3:
        reasons.append(f"only {available} of 4 agents produced a score")
    if present_weight < MIN_WEIGHT_PRESENT:
        reasons.append(f"agents carrying {1 - present_weight:.0%} of the learned weight produced no score")
    return {
        "expected_risk_percentile": round(raw, 4),
        "quantile": round(quantile, 4),
        "final_risk_score": round(score_from_percentile(quantile), 2),
        "final_risk_label": label,
        "label_confidence": None if confidence is None else round(confidence, 4),
        "calibrated": cal,
        "spread": round(spread, 4),
        "requires_human_review": bool(reasons),
        "review_reasons": reasons,
    }


MARKET_POLICY_INPUT = "MARKET_VOLATILITY_PERCENTILE"


MARKET_INPUTS = ("volatility_percentile", "mistral_card")


def market_policy_score(output: dict[str, Any], mode: str = "volatility_percentile") -> tuple[float | None, str]:
    """The market score on the scale the policy was learned on, and where it came from.

    ``mode`` is the policy's ``market_input``:

    * ``volatility_percentile`` (v1, ledger.csv): the past-60-day volatility
      percentile (score = 1 + 9 x percentile; agents/learning/ledger.py::agent_scores).
      A live LoRA output carries it as ``metrics.baseline_percentile``.
    * ``mistral_card`` (ledger_mistral.csv): the Mistral LoRA score exactly as the
      market agent card shows it (agents/learning/market_mistral.py). When the
      endpoint was unavailable the card shows the volatility rule instead; that
      score is used and reported as a fallback.
    """
    from agents.market.labels import score_from_percentile

    claim = str(output.get("claim_type", ""))
    if mode == "mistral_card":
        if claim == "LORA_MODEL_INFERENCE":
            return _num(output.get("risk_score")), "mistral_card"
        score, _ = market_policy_score(output, "volatility_percentile")
        return score, ("volatility_percentile_fallback" if score is not None else "unavailable")
    if claim == MARKET_POLICY_INPUT:
        return _num(output.get("risk_score")), "volatility_percentile"
    pct = _num((output.get("metrics") or {}).get("baseline_percentile"))
    if pct is None:
        pct = _num((output.get("metrics") or {}).get("percentile")) if "PERCENTILE" in claim else None
    if pct is None and output.get("ticker"):
        # Older reports (legacy MARKET_RULE_BASED formula) carry no percentile: recompute it
        # from the price data on the report's date, exactly as the ledger did.
        try:
            from agents.market.live_scoring import volatility_percentile
            from agents.market.prompt import prompt_for

            prompt = prompt_for(str(output["ticker"]).upper(), as_of=output.get("as_of_date"))
            baseline = volatility_percentile(str(output["ticker"]).upper(), prompt=prompt) if prompt else None
            pct = baseline["percentile"] if baseline else None
        except Exception:  # missing price files etc.
            pct = None
    if pct is not None:
        return score_from_percentile(pct), "volatility_percentile"
    # No percentile available (e.g. too little price history): the policy was not
    # learned on any other market signal, so leave the market agent out rather than misread it.
    return None, "unavailable"


def market_input_of(policy: dict[str, Any] | None) -> str:
    """Which market signal ``policy`` was learned on (policies before this field: the rule)."""
    mode = (policy or {}).get("market_input", "volatility_percentile")
    return mode if mode in MARKET_INPUTS else "volatility_percentile"


def scores_from_outputs(agent_outputs: list[dict[str, Any]],
                        market_input: str = "volatility_percentile") -> dict[str, float | None]:
    """Agent scores as the policy expects them (market on the signal it was learned on)."""
    scores: dict[str, float | None] = {key: None for key in AGENTS}
    for output in agent_outputs:
        key = AGENT_KEY.get(str(output.get("agent", "")))
        if key == "market":
            scores[key] = market_policy_score(output, market_input)[0]
        elif key:
            scores[key] = _num(output.get("risk_score", output.get("macro_risk_score")))
    return scores


def apply_to_outputs(policy: dict[str, Any], agent_outputs: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Final verdict under ``policy`` for the agent outputs of one live run."""
    mode = market_input_of(policy)
    scores = scores_from_outputs(agent_outputs, mode)
    result = predict(policy, scores)
    if result is None:
        return None
    market_output = next((o for o in agent_outputs if AGENT_KEY.get(str(o.get("agent", ""))) == "market"), {})
    market_shown = _num(market_output.get("risk_score")) if market_output else None
    market_input = market_policy_score(market_output, mode)[1] if market_output else "unavailable"
    weights = policy["weights"]
    avail_total = sum(weights[k] for k, v in result["calibrated"].items() if v is not None and weights.get(k, 0) > 0)
    contributions = []
    for key, name in AGENTS.items():
        cal = result["calibrated"][key]
        effective = (weights.get(key, 0) / avail_total) if cal is not None and avail_total else 0.0
        contributions.append({
            "agent": name,
            "raw_score": scores[key],
            "calibrated_percentile": None if cal is None else round(cal, 4),
            "learned_weight": round(weights.get(key, 0), 4),
            "baseline_weight": _current_weights()[key],
            "effective_weight": round(effective, 4),
            "status": "excluded (no score)" if scores[key] is None else "used",
            **({"shown_score": market_shown, "input": market_input} if key == "market" else {}),
        })
    return {**result, "contributions": contributions, "market_input": market_input,
            "policy_version": policy["version"], "policy_status": policy.get("status", "candidate")}


# ── fitting ─────────────────────────────────────────────────────────────────

def _rows(ledger: list[dict[str, str]]) -> list[dict[str, Any]]:
    rows = []
    for row in ledger:
        target = _num(row.get("target_pct"))
        if target is None:
            continue
        rows.append({
            "ticker": row["ticker"], "split": row["split"], "as_of": row["as_of"], "purpose": row["purpose"],
            "target": target, "target_label": row["target_label"],
            "scores": {k: _num(row.get(f"{k}_score")) for k in AGENTS},
        })
    return rows


def _fit_calibration(rows: list[dict[str, Any]]) -> dict[str, dict[str, list[float]]]:
    import numpy as np
    from sklearn.isotonic import IsotonicRegression

    calibration = {}
    for key in AGENTS:
        pairs = [(r["scores"][key], r["target"]) for r in rows if r["scores"][key] is not None]
        if len(pairs) < 20:
            calibration[key] = {"x": [1.0, 10.0], "y": [0.5, 0.5], "n": len(pairs)}
            continue
        x, y = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        model = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(x, y)
        calibration[key] = {"x": [round(float(v), 6) for v in model.X_thresholds_],
                            "y": [round(float(v), 6) for v in model.y_thresholds_], "n": len(pairs)}
        if len(calibration[key]["x"]) == 1:  # constant input
            calibration[key] = {"x": [1.0, 10.0], "y": [calibration[key]["y"][0]] * 2, "n": len(pairs)}
    return calibration


def _fit_weights(rows: list[dict[str, Any]], calibration: dict[str, Any], ridge: float) -> dict[str, float]:
    import numpy as np
    from scipy.optimize import minimize

    keys = list(AGENTS)
    stub = {"calibration": calibration}
    cal = np.array([[calibrated(stub, k, r["scores"][k]) if r["scores"][k] is not None else np.nan for k in keys] for r in rows])
    mask = ~np.isnan(cal)
    cal = np.nan_to_num(cal)
    y = np.array([r["target"] for r in rows])
    prior = np.array([BASELINE_WEIGHTS[k] for k in keys])

    def loss(w: Any) -> float:
        num = (cal * mask * w).sum(axis=1)
        den = (mask * w).sum(axis=1)
        pred = np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.5)
        return float(np.mean((pred - y) ** 2) + ridge * np.sum((w - prior) ** 2))

    result = minimize(loss, prior, method="SLSQP", bounds=[(0.0, 1.0)] * len(keys),
                      constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}])
    weights = np.clip(result.x, 0, None)
    weights = weights / weights.sum()
    return {k: round(float(v), 4) for k, v in zip(keys, weights)}


def _assemble(rows: list[dict[str, Any]], ridge: float) -> dict[str, Any]:
    import numpy as np

    calibration = _fit_calibration(rows)
    weights = _fit_weights(rows, calibration, ridge)
    stub = {"calibration": calibration, "weights": weights}
    raws, labels = [], []
    for r in rows:
        raw, _ = _weighted(stub, {k: calibrated(stub, k, r["scores"][k]) for k in AGENTS})
        if raw is not None:
            raws.append(raw)
            labels.append(r["target_label"])
    levels = [i / 100 for i in range(101)]
    quantiles = [float(v) for v in np.quantile(raws, levels)]
    # np.interp needs increasing x; break ties with a tiny epsilon
    for i in range(1, len(quantiles)):
        if quantiles[i] <= quantiles[i - 1]:
            quantiles[i] = quantiles[i - 1] + 1e-9
    return {
        "calibration": calibration, "weights": weights, "ridge": ridge,
        "prediction_quantiles": quantiles, "quantile_levels": levels,
        "review": _fit_review(raws, labels, quantiles, levels),
    }


def _fit_review(raws: list[float], truth: list[str], quantiles: list[float], levels: list[float]) -> dict[str, Any]:
    """Label hit rate per prediction-quantile bin on training rows; flag the least reliable bins."""
    from agents.market.labels import label_from_percentile

    hits, counts = [0] * REVIEW_BINS, [0] * REVIEW_BINS
    for raw, label in zip(raws, truth):
        q = min(max(_interp(raw, quantiles, levels), 0.0), 1.0)
        b = _bin_of(q, REVIEW_BINS)
        counts[b] += 1
        hits[b] += label_from_percentile(q) == label
    hit_rate = [(h + 1) / (n + 2) for h, n in zip(hits, counts)]  # Laplace smoothing
    worst = sorted(range(REVIEW_BINS), key=lambda b: (hit_rate[b], b))[:REVIEW_FLAG_BINS]
    return {
        "method": "selective classification: flag the lowest label hit-rate bins of the prediction quantile",
        "bins": REVIEW_BINS,
        "hit_rate": [round(v, 4) for v in hit_rate],
        "counts": counts,
        "flagged": [b in worst for b in range(REVIEW_BINS)],
    }


def _choose_ridge(rows: list[dict[str, Any]], folds: int = 5) -> tuple[float, dict[str, float]]:
    import random

    tickers = sorted({r["ticker"] for r in rows})
    random.Random(SEED).shuffle(tickers)
    fold_of = {t: i % folds for i, t in enumerate(tickers)}
    errors = {}
    for ridge in RIDGE_GRID:
        se, n = 0.0, 0
        for fold in range(folds):
            fit = [r for r in rows if fold_of[r["ticker"]] != fold]
            hold = [r for r in rows if fold_of[r["ticker"]] == fold]
            part = _assemble(fit, ridge)
            for r in hold:
                raw, _ = _weighted(part, {k: calibrated(part, k, r["scores"][k]) for k in AGENTS})
                if raw is not None:
                    se += (raw - r["target"]) ** 2
                    n += 1
        errors[str(ridge)] = se / max(n, 1)
    best = min(RIDGE_GRID, key=lambda value: errors[str(value)])
    return best, errors


# ── evaluation ──────────────────────────────────────────────────────────────

def _predictions(policy: dict[str, Any] | None, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        if policy is None:
            score = baseline_predict(r["scores"])
            if score is None:
                continue
            out.append({**r, "score": score, "label": _baseline_label(score), "review": None})
        else:
            pred = predict(policy, r["scores"])
            if pred is None:
                continue
            out.append({**r, "score": pred["final_risk_score"], "label": pred["final_risk_label"],
                        "review": pred["requires_human_review"]})
    return out


def _spearman(a: list[float], b: list[float]) -> float:
    ra, rb = _within_rank(a), _within_rank(b)
    n = len(ra)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra)
    vb = sum((y - mb) ** 2 for y in rb)
    return cov / math.sqrt(va * vb) if va and vb else float("nan")


def _macro_f1(truth: list[str], pred: list[str]) -> float:
    scores = []
    for label in ("LOW", "MODERATE", "HIGH"):
        tp = sum(t == label and p == label for t, p in zip(truth, pred))
        fp = sum(t != label and p == label for t, p in zip(truth, pred))
        fn = sum(t == label and p != label for t, p in zip(truth, pred))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(scores) / 3


def _metrics(preds: list[dict[str, Any]]) -> dict[str, float]:
    by_date: dict[str, list[dict[str, Any]]] = {}
    for p in preds:
        by_date.setdefault(p["as_of"], []).append(p)
    rhos, abs_err = [], []
    for group in by_date.values():
        if len(group) < 5:
            continue
        scores = [p["score"] for p in group]
        rho = _spearman(scores, [p["target"] for p in group])
        if rho == rho:
            rhos.append(rho)
        abs_err += [abs(rank - p["target"]) for rank, p in zip(_within_rank(scores), group)]
    truth = [p["target_label"] for p in preds]
    labels = [p["label"] for p in preds]
    return {
        "n": len(preds),
        "spearman": round(sum(rhos) / len(rhos), 4) if rhos else float("nan"),
        "rank_mae_pts": round(100 * sum(abs_err) / len(abs_err), 2) if abs_err else float("nan"),
        "accuracy": round(sum(t == p for t, p in zip(truth, labels)) / len(preds), 4) if preds else float("nan"),
        "macro_f1": round(_macro_f1(truth, labels), 4) if preds else float("nan"),
    }


def _within_rank(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = ((i + j) / 2 + 0.5) / len(values)
        i = j + 1
    return ranks


def compare(policy: dict[str, Any], rows: list[dict[str, Any]], bootstrap: int = BOOTSTRAP) -> dict[str, Any]:
    """Baseline vs policy on the same rows, with a company-clustered bootstrap CI of the difference."""
    import random

    base = {(p["ticker"], p["as_of"]): p for p in _predictions(None, rows)}
    new = {(p["ticker"], p["as_of"]): p for p in _predictions(policy, rows)}
    keys = sorted(set(base) & set(new))
    base_rows, new_rows = [base[k] for k in keys], [new[k] for k in keys]
    result = {"baseline": _metrics(base_rows), "learned": _metrics(new_rows)}
    result["delta"] = {m: round(result["learned"][m] - result["baseline"][m], 4) for m in ("spearman", "rank_mae_pts", "accuracy", "macro_f1")}

    by_ticker: dict[str, list[tuple[str, str]]] = {}
    for key in keys:
        by_ticker.setdefault(key[0], []).append(key)
    tickers = sorted(by_ticker)
    rng = random.Random(SEED)
    draws: dict[str, list[float]] = {m: [] for m in ("spearman", "rank_mae_pts", "macro_f1")}
    for _ in range(bootstrap if len(tickers) >= 10 else 0):
        sample = [k for t in rng.choices(tickers, k=len(tickers)) for k in by_ticker[t]]
        b, n = _metrics([base[k] for k in sample]), _metrics([new[k] for k in sample])
        for metric in draws:
            draws[metric].append(n[metric] - b[metric])
    ci = {}
    for metric, values in draws.items():
        values = sorted(v for v in values if v == v)
        if values:
            ci[metric] = [round(float(values[int(0.025 * len(values))]), 4), round(float(values[int(0.975 * len(values)) - 1]), 4)]
    result["delta_ci95"] = ci

    flagged = [p for p in new_rows if p["review"]]
    unflagged = [p for p in new_rows if p["review"] is False]
    if flagged and unflagged:
        ranks = {}
        for as_of in {p["as_of"] for p in new_rows}:
            group = [p for p in new_rows if p["as_of"] == as_of]
            for p, rank in zip(group, _within_rank([g["score"] for g in group])):
                ranks[(p["ticker"], as_of)] = abs(rank - p["target"])
        result["review"] = {
            "flag_rate": round(len(flagged) / len(new_rows), 4),
            "flagged_rank_mae_pts": round(100 * sum(ranks[(p["ticker"], p["as_of"])] for p in flagged) / len(flagged), 2),
            "unflagged_rank_mae_pts": round(100 * sum(ranks[(p["ticker"], p["as_of"])] for p in unflagged) / len(unflagged), 2),
            "flagged_label_accuracy": round(sum(p["label"] == p["target_label"] for p in flagged) / len(flagged), 4),
            "unflagged_label_accuracy": round(sum(p["label"] == p["target_label"] for p in unflagged) / len(unflagged), 4),
            "baseline_flag_rate_note": "the current critic flags any label disagreement (almost every company)",
        }
    return result


# ── learn / promote ─────────────────────────────────────────────────────────

def _split_fingerprint() -> str | None:
    path = LEARNING_DIR.parent / "eval" / "holdout_manifest.json"
    if path.exists():
        return json.loads(path.read_text()).get("fingerprint")
    return None


def _next_version() -> str:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    return f"v{len(list(HISTORY_DIR.glob('v*.json'))) + 1}"


def learn(ledger_path: Path = LEDGER_PATH) -> dict[str, Any]:
    ledger = read_ledger(ledger_path)
    claims = [r.get("market_claim", "") for r in ledger]
    market_input = "mistral_card" if claims.count("LORA_MODEL_INFERENCE") > len(claims) / 2 else "volatility_percentile"
    rows = _rows(ledger)
    train = [r for r in rows if r["split"] == "train" and r["purpose"] == "learn"]
    val = [r for r in rows if r["split"] == "val" and r["purpose"] == "learn"]
    test = [r for r in rows if r["split"] == "test" and r["as_of"] == TEST_DATE]
    if len(train) < 100 or len(val) < 30:
        raise SystemExit(f"Not enough ledger rows yet (train {len(train)}, val {len(val)}); let the ledger build finish.")

    ridge, cv = _choose_ridge(train)
    policy = {
        "version": _next_version(),
        "status": "candidate",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target": TARGET,
        "label_scheme": "ff_30_40_30_v2",
        "market_input": market_input,
        "ledger": ledger_path.name,
        "holdout_fingerprint": _split_fingerprint(),
        "learn_dates": sorted({r["as_of"] for r in train}),
        "n_train_rows": len(train),
        "cv_mse_by_ridge": cv,
        "baseline_weights": BASELINE_WEIGHTS,
        **_assemble(train, ridge),
    }
    validation = compare(policy, val)
    gate_ci = validation["delta_ci95"].get("spearman", [float("nan"), float("nan")])
    reasons = []
    if not (gate_ci[0] > 0):
        reasons.append(f"Spearman gain CI {gate_ci} does not exclude 0")
    if validation["delta"]["macro_f1"] < -GATE_F1_TOLERANCE:
        reasons.append(f"macro-F1 drops by {-validation['delta']['macro_f1']:.3f} (> {GATE_F1_TOLERANCE})")
    policy["gate"] = {"passed": not reasons, "reasons": reasons or ["Spearman gain CI excludes 0 and macro-F1 holds"],
                      "rule": f"val Spearman gain 95% CI > 0 and macro-F1 drop <= {GATE_F1_TOLERANCE}"}
    policy["validation"] = validation
    policy["test_report"] = compare(policy, test) if len(test) >= 10 else None
    policy["test_report_note"] = f"test companies at {TEST_DATE}; never used for fitting or the gate"

    POLICY_DIR.mkdir(parents=True, exist_ok=True)
    CANDIDATE_PATH.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    REPORT_PATH.write_text(render_report(policy), encoding="utf-8")
    return policy


def promote() -> dict[str, Any]:
    if not CANDIDATE_PATH.exists():
        raise SystemExit("No candidate policy. Run: python3 -m agents.learning.policy learn")
    policy = json.loads(CANDIDATE_PATH.read_text())
    if not policy.get("gate", {}).get("passed"):
        raise SystemExit("Candidate did not pass the validation gate: " + "; ".join(policy["gate"]["reasons"]))
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    if ACTIVE_PATH.exists():
        old = json.loads(ACTIVE_PATH.read_text())
        old["status"] = "retired"
        (HISTORY_DIR / f"{old['version']}.json").write_text(json.dumps(old, indent=2) + "\n")
    policy["status"] = "active"
    policy["approved_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ACTIVE_PATH.write_text(json.dumps(policy, indent=2) + "\n")
    (HISTORY_DIR / f"{policy['version']}.json").write_text(json.dumps(policy, indent=2) + "\n")
    CANDIDATE_PATH.unlink()
    return policy


def rollback() -> str:
    if not ACTIVE_PATH.exists():
        raise SystemExit("No active policy to roll back; the app already uses the baseline critic.")
    shutil.move(str(ACTIVE_PATH), str(POLICY_DIR / "rolled_back.json"))
    return "Active policy removed; the self-improving view falls back to the candidate or baseline."


def load(kind: str = "best") -> dict[str, Any] | None:
    """``active``, ``candidate`` or ``best`` (active if approved, else candidate)."""
    paths = {"active": [ACTIVE_PATH], "candidate": [CANDIDATE_PATH], "best": [ACTIVE_PATH, CANDIDATE_PATH]}[kind]
    for path in paths:
        if path.exists():
            return json.loads(path.read_text())
    return None


def ledger_of(policy: dict[str, Any] | None) -> Path:
    """The ledger a policy was learned on (v2: ledger_mistral.csv), so its market input matches."""
    name = (policy or {}).get("ledger")
    path = LEDGER_PATH.parent / name if name else LEDGER_PATH
    # Same ledger with the Fundamental column re-scored by the outcome-trained FinBERT the app
    # now runs (docs 27.17). Market/sentiment/macro/targets are identical, so v2 is unchanged.
    rescored = path.with_name(path.stem.removesuffix("_fundv2") + "_fundv2.csv")
    if rescored.exists():
        return rescored
    return path if path.exists() else LEDGER_PATH


def overview(policy: dict[str, Any], ledger_path: Path | None = None, split: str = "test") -> dict[str, Any]:
    """Company-by-company current vs learned verdicts against what actually happened.

    ``split="test"`` uses the test companies at TEST_DATE (never used for fitting
    or the gate); ``split="val"`` uses validation companies at the learning dates.
    """
    rows = _rows(read_ledger(ledger_path or ledger_of(policy)))
    if split == "test":
        rows = [r for r in rows if r["split"] == "test" and r["as_of"] == TEST_DATE]
    else:
        rows = [r for r in rows if r["split"] == split and r["purpose"] == "learn"]
    base = {(p["ticker"], p["as_of"]): p for p in _predictions(None, rows)}
    new = {(p["ticker"], p["as_of"]): p for p in _predictions(policy, rows)}
    companies, tally = [], {"both_right": 0, "only_learned_right": 0, "only_current_right": 0, "both_wrong": 0}
    for key in sorted(set(base) & set(new)):
        b, n = base[key], new[key]
        cur_ok, new_ok = b["label"] == b["target_label"], n["label"] == n["target_label"]
        outcome = ("both_right" if cur_ok and new_ok else "only_learned_right" if new_ok
                   else "only_current_right" if cur_ok else "both_wrong")
        tally[outcome] += 1
        companies.append({
            "ticker": key[0], "as_of": key[1],
            "current_score": round(b["score"], 2), "current_label": b["label"],
            "learned_score": round(n["score"], 2), "learned_label": n["label"], "learned_review": n["review"],
            "realized_label": b["target_label"], "realized_pct": round(b["target"], 4),
            "label_changed": b["label"] != n["label"], "outcome": outcome,
        })
    total = len(companies)
    return {
        "split": split,
        "as_of": TEST_DATE if split == "test" else ", ".join(sorted({c["as_of"] for c in companies})),
        "n": total,
        "current_accuracy": round((tally["both_right"] + tally["only_current_right"]) / total, 4) if total else None,
        "learned_accuracy": round((tally["both_right"] + tally["only_learned_right"]) / total, 4) if total else None,
        "tally": tally,
        "label_changed": sum(c["label_changed"] for c in companies),
        "companies": companies,
    }


def company_history(policy: dict[str, Any], ticker: str, ledger_path: Path | None = None) -> dict[str, Any]:
    """One company's current vs learned verdicts at every ledger date, against what happened.

    Each row says which split it belongs to: ``train`` rows were used to learn the
    policy (in-sample), ``val`` rows to gate it, ``test`` rows were never used.
    """
    ticker = ticker.upper()
    rows = [r for r in _rows(read_ledger(ledger_path or ledger_of(policy))) if r["ticker"].upper() == ticker]
    base = {r["as_of"]: r for r in _predictions(None, rows)}
    new = {r["as_of"]: r for r in _predictions(policy, rows)}
    history = []
    for as_of in sorted(set(base) & set(new)):
        b, n = base[as_of], new[as_of]
        history.append({
            "as_of": as_of, "split": b["split"], "purpose": b.get("purpose", ""),
            "current_score": round(b["score"], 2), "current_label": b["label"],
            "learned_score": round(n["score"], 2), "learned_label": n["label"], "learned_review": n["review"],
            "realized_label": b["target_label"], "realized_pct": round(b["target"], 4),
            "current_right": b["label"] == b["target_label"], "learned_right": n["label"] == n["target_label"],
        })
    return {"ticker": ticker, "history": history}


def summary(policy: dict[str, Any] | None) -> dict[str, Any] | None:
    if not policy:
        return None
    keep = ("version", "status", "created_at", "approved_at", "target", "label_scheme", "learn_dates",
            "n_train_rows", "weights", "baseline_weights", "ridge", "gate", "validation", "test_report",
            "test_report_note", "holdout_fingerprint")
    return {k: policy.get(k) for k in keep}


def render_report(policy: dict[str, Any]) -> str:
    v = policy["validation"]
    lines = [f"# Self-improving critic: candidate {policy['version']}", "",
             f"Target: `{policy['target']}` (forward 60-day realized volatility + max drawdown percentile).",
             f"Fitted on {policy['n_train_rows']} train company-dates ({', '.join(policy['learn_dates'])}); ridge {policy['ridge']}.",
             "", "## Weights", "", "| Agent | Current | Learned |", "|---|---:|---:|"]
    for key, name in AGENTS.items():
        lines.append(f"| {name} | {policy['baseline_weights'][key]:.2f} | {policy['weights'][key]:.2f} |")
    lines += ["", "## Validation (val companies, learning dates)", "",
              "| Metric | Current | Learned | Δ | 95% CI of Δ |", "|---|---:|---:|---:|---|"]
    for metric in ("spearman", "rank_mae_pts", "accuracy", "macro_f1"):
        lines.append(f"| {metric} | {v['baseline'][metric]} | {v['learned'][metric]} | {v['delta'][metric]} | {v['delta_ci95'].get(metric, '')} |")
    for name, block in (("validation", v), ("test", policy.get("test_report") or {})):
        r = block.get("review")
        if r:
            lines += ["", f"Review rule ({name}) flags {r['flag_rate']:.0%} of cases. Label accuracy: "
                      f"{r['flagged_label_accuracy']:.0%} flagged vs {r['unflagged_label_accuracy']:.0%} unflagged; "
                      f"rank error {r['flagged_rank_mae_pts']} vs {r['unflagged_rank_mae_pts']} pts."]
    lines += ["", f"**Gate: {'PASSED' if policy['gate']['passed'] else 'NOT PASSED'}**: " + "; ".join(policy["gate"]["reasons"])]
    if policy.get("test_report"):
        t = policy["test_report"]
        lines += ["", f"## Test report ({policy['test_report_note']})", "",
                  "| Metric | Current | Learned | 95% CI of Δ |", "|---|---:|---:|---|"]
        for metric in ("spearman", "rank_mae_pts", "accuracy", "macro_f1"):
            lines.append(f"| {metric} | {t['baseline'][metric]} | {t['learned'][metric]} | {t['delta_ci95'].get(metric, '')} |")
    lines += ["", "rank_mae_pts: mean |rank of score − realized percentile| in percentile points (lower is better)."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["learn", "status", "promote", "rollback"])
    parser.add_argument("--yes", action="store_true", help="confirm promote/rollback")
    parser.add_argument("--ledger", type=Path, default=LEDGER_PATH)
    args = parser.parse_args()
    if args.command == "learn":
        policy = learn(args.ledger)
        print(render_report(policy))
        print(f"Candidate written to {CANDIDATE_PATH}. Promote with: python3 -m agents.learning.policy promote --yes")
    elif args.command == "status":
        print(json.dumps({"active": summary(load("active")), "candidate": summary(load("candidate"))}, indent=2))
    elif args.command in {"promote", "rollback"}:
        if not args.yes:
            raise SystemExit(f"{args.command} changes which policy the app shows; re-run with --yes to confirm.")
        print(promote()["version"] + " is now active" if args.command == "promote" else rollback())


if __name__ == "__main__":
    main()
