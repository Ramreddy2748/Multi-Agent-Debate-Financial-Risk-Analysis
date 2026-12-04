"""Score every market model and baseline on the shared test sets under one label scheme.

Truth: ``meta.percentile`` and the LOW/MODERATE/HIGH label in
data/eval/market_forward/*.jsonl (scheme in agents/market/labels.py).

Every predictor is turned into a predicted PERCENTILE, then labelled with the
same 30/40/30 breakpoints:

* LLM adapters: their 1-10 score converted back to a percentile with the exact
  inverse of the scale they were trained on (``--trained-scheme``; current
  adapters were trained on v1). The conversion is strictly increasing, so it
  cannot change any model's ranking.
* Rule baseline and "past volatility" baseline: percentile of the predictor
  value among the TRAIN companies' values on the same as-of date (the same
  reference universe that defines the truth).
* Majority baseline: always MODERATE (the 40% class).

Metrics: accuracy, macro F1, percentile MAE (points), Spearman rho between the
predicted percentile and realized forward volatility, with 95% bootstrap CIs.

Usage:
    python3 agents/evaluation/score_market_models.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scipy.stats import spearmanr  # noqa: E402

from agents.evaluation.evaluate_market_rule import score as rule_score  # noqa: E402
from agents.evaluation.holdout import load_split, split_fingerprint  # noqa: E402
from agents.market.labels import (  # noqa: E402
    CITATIONS,
    LABELS,
    SCHEME,
    label_from_percentile,
    percentile,
    percentile_from_score,
    v1_percentile_from_score,
)
from agents.market.prompt import load_universe, prompt_for  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data" / "eval" / "market_forward"
MODELS_DIR = PROJECT_ROOT / "models"
REPORT_JSON = PROJECT_ROOT / "data" / "reports" / "market_model_comparison.json"
REPORT_MD = PROJECT_ROOT / "data" / "reports" / "market_model_comparison.md"
TEST_SETS = ("test", "test_same_period")
INVERSE = {"v1": v1_percentile_from_score, "v2": percentile_from_score}
DEFAULT_MODELS = {
    "Qwen 1.5B QLoRA": ("market_qwen15_lora", "v1"),
    "Phi-4-mini QLoRA": ("market_phi4mini_lora", "v1"),
    "Mistral 7B QLoRA": ("market_mistral7b_lora", "v1"),
    "Llama 3.2 3B QLoRA": ("market_llama3b_lora", "v1"),
}


def macro_f1(true: list[str], pred: list[str]) -> float:
    scores = []
    for label in LABELS:
        tp = sum(t == label and p == label for t, p in zip(true, pred))
        fp = sum(t != label and p == label for t, p in zip(true, pred))
        fn = sum(t == label and p != label for t, p in zip(true, pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(scores) / len(scores)


def metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    true = [r["true_label"] for r in rows]
    pred = [label_from_percentile(r["pred_pct"]) for r in rows]
    out = {
        "accuracy": sum(t == p for t, p in zip(true, pred)) / len(rows),
        "macro_f1": macro_f1(true, pred),
        "pct_mae_points": 100 * sum(abs(r["pred_pct"] - r["true_pct"]) for r in rows) / len(rows),
    }
    preds = [r["pred_pct"] for r in rows]
    out["spearman"] = float(spearmanr(preds, [r["fwd_vol"] for r in rows])[0]) if len(set(preds)) > 1 else float("nan")
    return out


def bootstrap(rows: list[dict[str, Any]], n: int = 1000, seed: int = 0) -> dict[str, list[float]]:
    rng = random.Random(seed)
    samples: dict[str, list[float]] = {}
    for _ in range(n):
        draw = [rows[rng.randrange(len(rows))] for _ in rows]
        for key, value in metrics(draw).items():
            if value == value:  # skip NaN
                samples.setdefault(key, []).append(value)
    return {k: [sorted(v)[int(0.025 * len(v))], sorted(v)[int(0.975 * len(v)) - 1]] for k, v in samples.items()}


def load_truth(name: str) -> dict[tuple[str, str], dict[str, Any]]:
    truth = {}
    for line in (DATA_DIR / f"{name}.jsonl").read_text().splitlines():
        row = json.loads(line)
        meta = row["meta"]
        if meta.get("label_scheme") != SCHEME:
            raise SystemExit(f"{name}.jsonl uses {meta.get('label_scheme')}; rebuild with build_forward_targets.py")
        truth[(meta["ticker"], meta["as_of_date"])] = {
            "true_pct": meta["percentile"],
            "true_label": json.loads(row["messages"][2]["content"])["market_risk_label"],
            "fwd_vol": meta["forward_vol_pct"],
            "features": json.loads(row["messages"][1]["content"])["features"],
        }
    return truth


def reference_values(as_of: str, fn: Callable[[dict[str, Any]], float], cache: dict) -> list[float]:
    """Predictor values of all TRAIN companies on ``as_of`` (same universe as the truth)."""
    if as_of not in cache:
        split = load_split()
        feats = []
        for ticker, rows in load_universe().items():
            if split.get(ticker) == "train":
                built = prompt_for(ticker, rows=rows, as_of=as_of)
                if built:
                    feats.append(built["features"])
        cache[as_of] = feats
    return sorted(fn(f) for f in cache[as_of])


def baseline_rows(truth: dict, fn: Callable[[dict[str, Any]], float], cache: dict) -> list[dict[str, Any]]:
    refs: dict[str, list[float]] = {}
    rows = []
    for (ticker, as_of), t in truth.items():
        if as_of not in refs:
            refs[as_of] = reference_values(as_of, fn, cache)
        rows.append({**t, "ticker": ticker, "pred_pct": percentile(fn(t["features"]), refs[as_of])})
    return rows


def model_rows(truth: dict, pred_path: Path, trained_scheme: str) -> tuple[list[dict[str, Any]], int, int]:
    inverse = INVERSE[trained_scheme]
    rows, total, parsed = [], 0, 0
    for line in pred_path.read_text().splitlines():
        p = json.loads(line)
        total += 1
        meta = p.get("meta") or {}
        key = (meta.get("ticker") or p.get("ticker"), meta.get("as_of_date"))
        if p.get("pred_score") is None or key not in truth:
            continue
        parsed += 1
        rows.append({**truth[key], "ticker": key[0], "pred_pct": inverse(p["pred_score"])})
    return rows, total, parsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    cache: dict = {}
    results = []
    for test_set in TEST_SETS:
        truth = load_truth(test_set)
        entries: list[tuple[str, list[dict[str, Any]], dict[str, Any]]] = [
            ("Rule baseline", baseline_rows(truth, rule_score, cache), {}),
            ("Past 60-day volatility", baseline_rows(truth, lambda f: float(f["annualized_volatility"]), cache), {}),
            ("Always MODERATE", [{**t, "pred_pct": 0.5} for t in truth.values()], {}),
        ]
        for name, (folder, scheme) in DEFAULT_MODELS.items():
            path = MODELS_DIR / folder / f"predictions_{test_set}.jsonl"
            if path.exists():
                rows, total, parsed = model_rows(truth, path, scheme)
                entries.append((name, rows, {"parse_rate": parsed / total if total else 0.0, "trained_scheme": scheme}))
        for name, rows, extra in entries:
            m = metrics(rows)
            ci = bootstrap(rows, args.bootstrap) if name != "Always MODERATE" else {}
            results.append({"model": name, "test_set": test_set, "n": len(rows), **extra,
                            **{k: round(v, 4) for k, v in m.items()},
                            "ci95": {k: [round(a, 4), round(b, 4)] for k, (a, b) in ci.items()}})

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "label_scheme": SCHEME,
        "label_rule": "LOW <= 30th percentile < MODERATE <= 70th percentile < HIGH, of forward 60-day realized "
                      "volatility among training companies on the same date",
        "citations": CITATIONS,
        "holdout_fingerprint": split_fingerprint(),
        "results": results,
    }
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def fmt(r: dict, key: str, digits: int = 3) -> str:
        ci = r["ci95"].get(key)
        return f"{r[key]:.{digits}f}" + (f" [{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]" if ci else "")

    lines = ["# Market model comparison (Fama-French 30/40/30 labels)", "",
             f"Generated `{report['generated_at']}` · split fingerprint `{report['holdout_fingerprint']}`", "",
             report["label_rule"] + ". 95% bootstrap intervals in brackets.", ""]
    for test_set in TEST_SETS:
        lines += [f"## {test_set}", "", "| Model | n | Valid output | Accuracy | Macro F1 | Percentile MAE (pts) | Spearman ρ |",
                  "|---|---:|---:|---|---|---|---|"]
        for r in (x for x in results if x["test_set"] == test_set):
            valid = f"{r['parse_rate']:.3f}" if "parse_rate" in r else "—"
            lines.append(f"| {r['model']} | {r['n']} | {valid} | {fmt(r, 'accuracy')} | {fmt(r, 'macro_f1')} | "
                         f"{fmt(r, 'pct_mae_points', 1)} | {fmt(r, 'spearman')} |")
        lines.append("")
    lines += ["## Sources", ""] + [f"- {c}" for c in CITATIONS]
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
