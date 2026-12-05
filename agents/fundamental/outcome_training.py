"""Retrain the Fundamental FinBERT on realized outcomes (docs section 27.17).

What changed versus the first FinBERT (docs 27.16):
  1. Units: money fields are normalized to USD millions (raw-dollar debt/revenue / 1e6).
  2. Same text in training and serving: both use finbert.create_fundamental_text_v2,
     built from the filing that was public on the assessment date, with its age.
  3. Labels are what actually happened: the 30/40/30 label of each company's realized
     60-day risk (volatility + drawdown percentile) from the learning ledger, instead of
     the rule-based formula's label.

Splits follow the ledger: TRAIN companies fit the model, VAL companies pick the epoch,
TEST companies are scored once at the end. Learning dates only (purpose == learn).

    python3 -m agents.fundamental.outcome_training build     # examples -> data/gold/fundamental_outcome_examples.jsonl
    python3 -m agents.fundamental.outcome_training train     # -> models/fundamental_finbert_outcome
    python3 -m agents.fundamental.outcome_training evaluate  # old vs new FinBERT on val and test
    python3 -m agents.fundamental.outcome_training score-ledger  # ledger copy with the new fundamental scores
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from agents.fundamental import finbert as fb
from agents.learning import policy as learned
from agents.market import labels as ff_labels

PROJECT_ROOT = fb.PROJECT_ROOT
SILVER_DIR = PROJECT_ROOT / "data" / "silver"
EXAMPLES_PATH = PROJECT_ROOT / "data" / "gold" / "fundamental_outcome_examples.jsonl"
MODEL_DIR = PROJECT_ROOT / "models" / "fundamental_finbert_outcome"
CLAIM_TYPE = "FINBERT_MODEL_INFERENCE"


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def filing_as_of(ticker: str, as_of: str, company: str | None = None) -> dict[str, Any] | None:
    """The filing the live agent would use on ``as_of`` (same filter and ordering as run_fundamental_agent)."""
    from agents.orchestrator.critic_agent import _latest_row

    rows = [r for r in _read_csv(SILVER_DIR / f"silver_edgar_{ticker}.csv")
            if str(r.get("filed") or "")[:10] and str(r.get("filed"))[:10] <= as_of[:10]]
    row = _latest_row(rows, ("end_date", "filed"))
    if not row:
        return None
    return {**row, "ticker": ticker, "company": company or row.get("company") or ticker}


def _ledger_rows(ledger: Path) -> list[dict[str, str]]:
    with ledger.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def build_examples(ledger: Path) -> list[dict[str, Any]]:
    examples = []
    for r in _ledger_rows(ledger):
        if r.get("purpose", "learn") != "learn" or r.get("target_label") not in fb.LABEL2ID:
            continue
        row = filing_as_of(r["ticker"], r["price_date"] or r["as_of"])
        if row is None:
            continue
        examples.append({
            "ticker": r["ticker"], "split": r["split"], "as_of": r["as_of"], "price_date": r["price_date"],
            "text": fb.create_fundamental_text_v2(row, r["price_date"] or r["as_of"]),
            "label": fb.LABEL2ID[r["target_label"]], "risk_label": r["target_label"],
            "target_pct": float(r["target_pct"]),
            "old_score": learned._num(r.get("fundamental_score")) if "FALLBACK" not in (r.get("fundamental_claim") or "") else None,
        })
    return examples


def load_examples(path: Path = EXAMPLES_PATH) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def _expected_scores(probs: np.ndarray) -> list[float]:
    return [fb.score_from_probabilities({fb.ID2LABEL[i]: float(p) for i, p in enumerate(row)}) for row in probs]


def _macro_f1(truth: list[str], pred: list[str]) -> float:
    f1s = []
    for label in ff_labels.LABELS:
        tp = sum(t == label and p == label for t, p in zip(truth, pred))
        fp = sum(t != label and p == label for t, p in zip(truth, pred))
        fn = sum(t == label and p != label for t, p in zip(truth, pred))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f1s) / len(f1s)


def train(args: Any) -> None:
    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainingArguments)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    examples = load_examples(Path(args.examples))
    train_rows = [e for e in examples if e["split"] == "train"]
    val_rows = [e for e in examples if e["split"] == "val"]
    print(f"train {len(train_rows)} rows {dict(Counter(e['risk_label'] for e in train_rows))} | val {len(val_rows)} rows")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    lengths = [len(tokenizer(e["text"])["input_ids"]) for e in train_rows]
    print(f"token length max {max(lengths)} (max_len {args.max_len})")

    def dataset(rows: list[dict[str, Any]]) -> Any:
        ds = Dataset.from_list([{"text": e["text"], "label": e["label"]} for e in rows])
        ds = ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=args.max_len), batched=True)
        return ds.remove_columns(["text"])

    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=3, id2label=fb.ID2LABEL, label2id=fb.LABEL2ID, ignore_mismatched_sizes=True)
    val_truth_pct = [e["target_pct"] for e in val_rows]

    def compute_metrics(eval_pred: Any) -> dict[str, float]:
        logits, _ = eval_pred
        probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
        return {"spearman": float(learned._spearman(_expected_scores(probs), val_truth_pct))}

    out = Path(args.output_dir)
    training_args = TrainingArguments(
        output_dir=str(out / "checkpoints"), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=64,
        learning_rate=args.learning_rate, weight_decay=0.01, warmup_steps=30, logging_steps=20,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1, load_best_model_at_end=True,
        metric_for_best_model="spearman", greater_is_better=True, report_to="none", seed=args.seed)
    trainer = Trainer(model=model, args=training_args, train_dataset=dataset(train_rows),
                      eval_dataset=dataset(val_rows), data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
                      compute_metrics=compute_metrics, processing_class=tokenizer)
    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(str(out))
    tokenizer.save_pretrained(str(out))
    history = [h for h in trainer.state.log_history if "eval_spearman" in h]
    meta = {
        "text_format": fb.TEXT_FORMAT_V2, "max_len": args.max_len, "base_model": args.base_model,
        "label_source": "realized 60-day risk (vol + drawdown percentile), 30/40/30 labels, learning ledger",
        "ledger": Path(args.ledger).name if args.ledger else None,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "train_rows": len(train_rows), "val_rows": len(val_rows), "seed": args.seed,
        "epochs": args.epochs, "learning_rate": args.learning_rate, "batch_size": args.batch_size,
        "val_spearman_by_epoch": [round(h["eval_spearman"], 4) for h in history],
        "selected_val_spearman": round(metrics["eval_spearman"], 4),
        "score": "1 + 9 x (0.15 P(LOW) + 0.50 P(MODERATE) + 0.85 P(HIGH))",
    }
    (out / fb.META_FILE).write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=1))


def _runtime(model_dir: Path) -> dict[str, Any]:
    fb._RUNTIME = None
    runtime = fb._load_runtime(model_dir)
    if runtime is None:
        raise SystemExit(f"Cannot load model from {model_dir}")
    return runtime


def new_scores(examples: list[dict[str, Any]], model_dir: Path) -> list[float]:
    runtime = _runtime(model_dir)
    max_len = int(runtime["meta"].get("max_len", 180))
    scores: list[float] = []
    for i in range(0, len(examples), 64):
        probs = fb.finbert_probabilities([e["text"] for e in examples[i:i + 64]], runtime, max_len)
        scores.extend(_expected_scores(probs))
    return scores


def new_scores_and_probs(examples: list[dict[str, Any]], model_dir: Path) -> tuple[list[float], np.ndarray]:
    runtime = _runtime(model_dir)
    max_len = int(runtime["meta"].get("max_len", 180))
    probs = np.concatenate([fb.finbert_probabilities([e["text"] for e in examples[i:i + 64]], runtime, max_len)
                            for i in range(0, len(examples), 64)])
    return _expected_scores(probs), probs


def evaluate(examples: list[dict[str, Any]], model_dir: Path) -> dict[str, Any]:
    """Old vs new FinBERT. Spearman picks the epoch; everything else is reported, not optimized."""
    scores, probs = new_scores_and_probs(examples, model_dir)
    for e, s, p in zip(examples, scores, probs):
        e["new_score"] = s
        e["new_probs"] = p
    report: dict[str, Any] = {}
    for name, key in (("old_finbert_rule_labels", "old_score"), ("new_finbert_outcome_labels", "new_score")):
        ref = sorted(e[key] for e in examples if e["split"] == "train" and e[key] is not None)
        report[name] = {}
        for split in ("train", "val", "test"):
            part = [e for e in examples if e["split"] == split and e[key] is not None]
            truth = [e["risk_label"] for e in part]
            target = [e["target_pct"] for e in part]
            pred = [ff_labels.label_from_percentile(ff_labels.percentile(e[key], ref)) for e in part]

            def mean_target(label: str) -> float | None:
                vals = [t for t, p in zip(target, pred) if p == label]
                return sum(vals) / len(vals) if vals else None

            hi, lo = mean_target("HIGH"), mean_target("LOW")
            row = {
                "n": len(part),
                "spearman": round(learned._spearman([e[key] for e in part], target), 4),
                "macro_f1_30_40_30": round(_macro_f1(truth, pred), 4),
                "accuracy_30_40_30": round(sum(t == p for t, p in zip(truth, pred)) / len(part), 4),
                # Bates-Granger error: score on the percentile scale vs realized percentile.
                "mse_percentile_scale": round(sum(((e[key] - 1) / 9 - e["target_pct"]) ** 2 for e in part) / len(part), 5),
                "realized_pct_HIGH_minus_LOW": None if hi is None or lo is None else round(hi - lo, 4),
                "label_share": {lab: round(pred.count(lab) / len(pred), 3) for lab in ff_labels.LABELS},
            }
            if key == "new_score":  # the old model's probabilities were never stored in the ledger
                row["log_loss"] = round(float(np.mean([-math.log(max(e["new_probs"][e["label"]], 1e-12))
                                                       for e in part])), 4)
            report[name][split] = row
    report["reference_log_loss_uniform"] = round(math.log(3), 4)
    return report


def score_ledger(ledger: Path, model_dir: Path, out: Path) -> None:
    """Copy of the ledger with the fundamental columns re-scored by the new model (all rows, both purposes)."""
    runtime = _runtime(model_dir)
    max_len = int(runtime["meta"].get("max_len", 180))
    rows = _ledger_rows(ledger)
    todo = []
    for r in rows:
        filing = filing_as_of(r["ticker"], r["price_date"] or r["as_of"])
        if filing is None:
            continue
        todo.append((r, fb.create_fundamental_text_v2(filing, r["price_date"] or r["as_of"])))
    for i in range(0, len(todo), 64):
        batch = todo[i:i + 64]
        probs = fb.finbert_probabilities([t for _, t in batch], runtime, max_len)
        for (r, _), p in zip(batch, probs):
            by_label = {fb.ID2LABEL[j]: float(x) for j, x in enumerate(p)}
            r["fundamental_score"] = fb.score_from_probabilities(by_label)
            r["fundamental_label"] = max(by_label, key=by_label.get)
            r["fundamental_confidence"] = round(max(by_label.values()), 4)
            r["fundamental_claim"] = CLAIM_TYPE
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"re-scored {len(todo)} of {len(rows)} ledger rows -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build", "train", "evaluate", "score-ledger"])
    parser.add_argument("--ledger", default=None, help="Defaults to the active policy's ledger.")
    parser.add_argument("--examples", default=str(EXAMPLES_PATH))
    parser.add_argument("--output-dir", default=str(MODEL_DIR))
    parser.add_argument("--base-model", default="ProsusAI/finbert")
    parser.add_argument("--epochs", type=float, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    ledger = Path(args.ledger) if args.ledger else learned.ledger_of(learned.load("active"))
    args.ledger = str(ledger)

    if args.command == "build":
        examples = build_examples(ledger)
        Path(args.examples).parent.mkdir(parents=True, exist_ok=True)
        with Path(args.examples).open("w", encoding="utf-8") as fh:
            for e in examples:
                fh.write(json.dumps(e) + "\n")
        print(f"{len(examples)} examples -> {args.examples}")
        print({s: dict(Counter(e["risk_label"] for e in examples if e["split"] == s)) for s in ("train", "val", "test")})
        print("example:", examples[0]["text"])
    elif args.command == "train":
        train(args)
    elif args.command == "evaluate":
        print(json.dumps(evaluate(load_examples(Path(args.examples)), Path(args.output_dir)), indent=1))
    else:
        out = Path(args.out) if args.out else ledger.with_name(ledger.stem + "_fundv2.csv")
        score_ledger(ledger, Path(args.output_dir), out)


if __name__ == "__main__":
    main()
