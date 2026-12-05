"""Fit the current critic's Bates-Granger weights and 30/40/30 reference.

    python3 -m agents.learning.bates_granger fit      # write agents/orchestrator/critic_weights.json
    python3 -m agents.learning.bates_granger compare  # hand rule vs Bates-Granger on val and test

Fitting uses TRAIN companies on the learning dates only (split == train,
purpose == learn), so validation and test stay untouched. Each agent's error is
its score on the percentile scale, (score - 1) / 9, minus the realized 60-day
risk percentile (target_pct). Weight_i = (1 / MSE_i) / sum_j (1 / MSE_j)
(Bates & Granger 1969).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agents.learning import policy as learned
from agents.market import labels as ff_labels
from agents.orchestrator import critic_rule

KEYS = list(critic_rule.AGENT_NAMES)


def _num(value: Any) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def load_rows(ledger: Path) -> list[dict[str, Any]]:
    rows = []
    with ledger.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            target = _num(r.get("target_pct"))
            if target is None:
                continue
            rows.append({
                "ticker": r["ticker"], "split": r["split"], "purpose": r.get("purpose", "learn"),
                "as_of": r.get("as_of"), "target": target, "target_label": r.get("target_label"),
                "scores": {k: _num(r.get(f"{k}_score")) for k in KEYS},
                "claims": {k: r.get(f"{k}_claim") or "" for k in KEYS},
            })
    return rows


def _combine(weights: dict[str, float], scores: dict[str, float | None]) -> float | None:
    present = {k: v for k, v in scores.items() if v is not None}
    total = sum(weights[k] for k in present)
    return sum(weights[k] * v for k, v in present.items()) / total if total else None


def fit(ledger: Path) -> dict[str, Any]:
    rows = load_rows(ledger)
    train = [r for r in rows if r["split"] == "train" and r["purpose"] == "learn"]
    mse, counts = {}, {}
    for k in KEYS:
        errs = [((r["scores"][k] - 1) / 9 - r["target"]) ** 2 for r in train if r["scores"][k] is not None]
        counts[k] = len(errs)
        mse[k] = sum(errs) / len(errs)
    inverse = {k: 1 / mse[k] for k in KEYS}
    weights = {k: round(inverse[k] / sum(inverse.values()), 4) for k in KEYS}
    weights[KEYS[-1]] = round(1 - sum(weights[k] for k in KEYS[:-1]), 4)  # sum exactly 1
    reference = sorted(round(a, 4) for a in (_combine(weights, r["scores"]) for r in train) if a is not None)
    # Per-agent references for 30/40/30 agent labels (market already labels itself this way).
    agent_reference = {}
    for k in ("fundamental", "sentiment", "macro"):
        # Model outputs only: fallback placeholders (a flat 5.0) are not the model's scale.
        have = [r for r in train if r["scores"][k] is not None and "FALLBACK" not in r["claims"][k].upper()]
        agent_reference[k] = {
            "claim_types": sorted({r["claims"][k] for r in have if r["claims"][k]}),
            "scores": sorted(round(r["scores"][k], 4) for r in have),
        }
    return {
        "method": "bates_granger_inverse_mse",
        "label_scheme": ff_labels.SCHEME,
        "fitted_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "fitted_on": {"ledger": ledger.name, "split": "train", "purpose": "learn",
                      "dates": sorted({r["as_of"] for r in train}), "rows_per_agent": counts},
        "mse_vs_realized_percentile": {k: round(v, 5) for k, v in mse.items()},
        "weights": weights,
        "hand_weights_replaced": critic_rule.HAND_WEIGHTS,
        "citations": critic_rule.CITATIONS,
        "reference": reference,
        "agent_reference": agent_reference,
    }


# ── comparison on held-out rows ────────────────────────────────────────────

def _hand_label(score: float) -> str:
    return "LOW" if score <= 3.5 else "MODERATE" if score <= 6.0 else "HIGH"


def _macro_f1(truth: list[str], pred: list[str]) -> float:
    f1s = []
    for label in ff_labels.LABELS:
        tp = sum(t == label and p == label for t, p in zip(truth, pred))
        fp = sum(t != label and p == label for t, p in zip(truth, pred))
        fn = sum(t == label and p != label for t, p in zip(truth, pred))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f1s) / len(f1s)


def compare(ledger: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    rows = load_rows(ledger)
    out: dict[str, Any] = {}
    for split in ("val", "test"):
        part = [r for r in rows if r["split"] == split and r["purpose"] == "learn"]
        res = {}
        for name, w, use_ff in (("hand_3.5_6.0", critic_rule.HAND_WEIGHTS, False),
                                ("hand_30_40_30", critic_rule.HAND_WEIGHTS, True),
                                ("bates_granger_30_40_30", cfg["weights"], True)):
            ref = sorted(a for a in (_combine(w, r["scores"]) for r in rows
                                     if r["split"] == "train" and r["purpose"] == "learn") if a is not None)
            avgs, truth_pct, truth_lab = [], [], []
            for r in part:
                a = _combine(w, r["scores"])
                if a is not None:
                    avgs.append(a)
                    truth_pct.append(r["target"])
                    truth_lab.append(r["target_label"])
            if use_ff:
                pred = [ff_labels.label_from_percentile(ff_labels.percentile(a, ref)) for a in avgs]
            else:
                pred = [_hand_label(a) for a in avgs]
            res[name] = {
                "n": len(avgs),
                "spearman": round(learned._spearman(avgs, truth_pct), 4),
                "macro_f1": round(_macro_f1(truth_lab, pred), 4),
                "label_share": {lab: round(pred.count(lab) / len(pred), 3) for lab in ff_labels.LABELS},
            }
        out[split] = res
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["fit", "compare"])
    parser.add_argument("--ledger", type=Path, default=None, help="Defaults to the active policy's ledger.")
    args = parser.parse_args()
    ledger = args.ledger or learned.ledger_of(learned.load("active"))
    if args.command == "fit":
        cfg = fit(ledger)
        critic_rule.CONFIG_PATH.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in cfg.items() if k not in ("reference", "agent_reference")}, indent=1))
        print("agent label references:", {k: (len(v["scores"]), v["claim_types"]) for k, v in cfg["agent_reference"].items()})
        print(f"reference: {len(cfg['reference'])} training rows -> {critic_rule.CONFIG_PATH}")
    else:
        cfg = json.loads(critic_rule.CONFIG_PATH.read_text(encoding="utf-8"))
        print(json.dumps(compare(ledger, cfg), indent=1))


if __name__ == "__main__":
    main()
