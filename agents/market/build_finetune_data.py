"""
Build market/volatility-only LoRA training data.

Input artifacts:
  - data/gold/gold_risk_scores_ALL.csv
  - data/silver/silver_prices_<TICKER>.csv

Output:
  - data/gold/market_sentiment_finetune_data.jsonl

Each JSONL row follows the chat-message format expected by
agents/finetune_lora.py.
"""

#
# LEGACY: this builds the old "market_only_v1" dataset (target = Gold
# volatility_risk). New market adapters are trained on the point-in-time
# forward-volatility data from agents/evaluation/build_forward_targets.py, whose
# prompt format (agents/market/prompt.py) is the one the live app serves.

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import config
from agents.market.rule_based import MarketAgent


DEFAULT_GOLD_PATH = PROJECT_ROOT / config.LOCAL_GOLD / "gold_risk_scores_ALL.csv"
DEFAULT_OUT_PATH = PROJECT_ROOT / config.LOCAL_GOLD / "market_sentiment_finetune_data.jsonl"


def _safe_float(value: Any, default: float | None = None) -> float | None:
    try:
        if value in (None, "", "nan", "NaN"):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _risk_label(score: float) -> str:
    if score <= config.RISK_SCORE_LOW:
        return "LOW"
    if score <= config.RISK_SCORE_HIGH:
        return "MODERATE"
    return "HIGH"


def _read_gold(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _rounded_features(features: dict[str, Any]) -> dict[str, Any]:
    rounded = {}
    for key, value in features.items():
        number = _safe_float(value)
        if number is None:
            rounded[key] = value
        else:
            rounded[key] = round(number, 6)
    return rounded


def _target_from_gold(row: dict[str, str]) -> tuple[float, str]:
    volatility = _safe_float(row.get("volatility_risk"))
    composite = _safe_float(row.get("composite_risk"), 5.0) or 5.0

    if volatility is not None:
        score = volatility
    else:
        score = composite

    score = round(max(1.0, min(10.0, score)), 2)
    return score, _risk_label(score)


def build_example(row: dict[str, str], agent: MarketAgent) -> dict[str, Any] | None:
    ticker = row["ticker"].upper()
    try:
        analysis = asdict(agent.analyze(ticker))
    except Exception as exc:
        print(f"Skipping {ticker}: {exc}")
        return None

    target_score, target_label = _target_from_gold(row)
    features = _rounded_features(analysis["features"])
    # Do not include Gold target columns in the input prompt. The target is
    # derived from volatility_risk below; including any gold_* field would let
    # the model copy the answer and would invalidate evaluation.
    features["sector"] = row.get("sector") or "Unknown sector"

    prompt = {
        "ticker": ticker,
        "task": "Assess market volatility and price risk.",
        "feature_schema": "market_only_v1",
        "features": features,
        "evidence": analysis["evidence"],
        "output_rules": [
            "Return strict JSON only.",
            "Use Yahoo-derived market and volatility features only.",
            "Classify risk as LOW, MODERATE, or HIGH.",
        ],
    }
    response = {
        "market_risk_score": target_score,
        "market_risk_label": target_label,
        "explanation": (
            "Use volatility, beta, drawdown, trend, and YTD return evidence "
            "to justify the market risk score."
        ),
    }

    return {
        "messages": [
            {
                "role": "system",
                "content": "You are a market volatility risk analyst. Return strict JSON.",
            },
            {"role": "user", "content": json.dumps(prompt, separators=(",", ":"))},
            {"role": "assistant", "content": json.dumps(response, separators=(",", ":"))},
        ]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build market-only fine-tuning JSONL.")
    parser.add_argument("--gold-path", default=str(DEFAULT_GOLD_PATH))
    parser.add_argument("--out", default=str(DEFAULT_OUT_PATH))
    args = parser.parse_args()

    gold_path = Path(args.gold_path)
    out_path = Path(args.out)
    if not gold_path.exists():
        raise SystemExit(f"Gold table not found: {gold_path}")

    agent = MarketAgent(silver_dir=str(PROJECT_ROOT / config.LOCAL_SILVER))
    rows = _read_gold(gold_path)
    examples = []
    label_counts = {"LOW": 0, "MODERATE": 0, "HIGH": 0}

    for row in rows:
        example = build_example(row, agent)
        if example is None:
            continue
        examples.append(example)
        assistant = json.loads(example["messages"][-1]["content"])
        label_counts[assistant["market_risk_label"]] += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=True) + "\n")

    print(f"Wrote {len(examples)} examples to {out_path}")
    print(f"Label counts: {label_counts}")


if __name__ == "__main__":
    main()
