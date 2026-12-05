"""Canonical ticker-level train/val/test split shared by every agent evaluation.

Why this exists
---------------
Before this module each model was scored on a different subset (Qwen: 50 random
rows of its own training file, rule baseline: 78 rows, FinBERT: its checkpoint-
selection split). Those numbers are not comparable. This module fixes ONE split
by ticker, persists it to ``data/eval/holdout_split.csv`` and exports sanitized
per-split JSONL files so that training uses only ``train``, model selection uses
only ``val`` and every reported metric uses the same ``test`` tickers.

The split is stratified by sector x market-risk label (derived from Gold
``volatility_risk`` with the same 3.5 / 6.0 thresholds as the agents) so that
small sectors and the HIGH class appear in every split.

Usage
-----
    # 1. create (or verify) the split -- refuses to overwrite unless --force
    python3 agents/evaluation/holdout.py build

    # 2. export sanitized per-split JSONL for an agent dataset
    python3 agents/evaluation/holdout.py export \
        --jsonl data/gold/market_sentiment_finetune_data.jsonl --name market

    # 3. check whether an existing training file overlaps the test tickers
    python3 agents/evaluation/holdout.py audit \
        --jsonl data/gold/market_sentiment_finetune_data.jsonl
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GOLD_PATH = PROJECT_ROOT / "data" / "gold" / "gold_risk_scores_ALL.csv"
EVAL_DIR = PROJECT_ROOT / "data" / "eval"
SPLIT_PATH = EVAL_DIR / "holdout_split.csv"
MANIFEST_PATH = EVAL_DIR / "holdout_manifest.json"
# Frozen copy of the Gold table the split was drawn from. Gold is rebuilt whenever data is
# refreshed (e.g. to 2026-11-30); the split must not move with it, so rebuilds use this copy.
SOURCE_GOLD_PATH = EVAL_DIR / "holdout_source_gold.csv"

SPLITS = ("train", "val", "test")
DEFAULT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
DEFAULT_SEED = 42


def risk_label(score: float) -> str:
    return "LOW" if score <= 3.5 else "MODERATE" if score <= 6.0 else "HIGH"


def _read_gold(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if row.get("ticker")]


def _allocate(n: int, fractions: dict[str, float]) -> dict[str, int]:
    """Largest-remainder allocation of n items; guarantees >=1 test/val when n>=3."""
    raw = {name: n * fractions[name] for name in SPLITS}
    counts = {name: int(raw[name]) for name in SPLITS}
    for name in sorted(SPLITS, key=lambda s: raw[s] - counts[s], reverse=True)[: n - sum(counts.values())]:
        counts[name] += 1
    if n >= 3:
        for name in ("test", "val"):
            if counts[name] == 0:
                counts[name] = 1
                counts["train"] -= 1
    return counts


def build_split(
    gold_path: Path | None = None,
    fractions: dict[str, float] = DEFAULT_FRACTIONS,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, str]]:
    if gold_path is None:
        gold_path = SOURCE_GOLD_PATH if SOURCE_GOLD_PATH.exists() else GOLD_PATH
    rows = _read_gold(gold_path)
    strata: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        try:
            label = risk_label(float(row["volatility_risk"]))
        except (KeyError, TypeError, ValueError):
            label = "UNKNOWN"
        sector = row.get("sector") or "Unknown"
        strata[(sector, label)].append({"ticker": row["ticker"].upper(), "sector": sector, "market_label": label})

    rng = random.Random(seed)
    assigned: list[dict[str, str]] = []
    leftovers: list[dict[str, str]] = []
    for key in sorted(strata):
        members = sorted(strata[key], key=lambda item: item["ticker"])
        rng.shuffle(members)
        if len(members) < 3:
            leftovers.extend(members)  # too small to stratify; pooled below
            continue
        counts = _allocate(len(members), fractions)
        cursor = 0
        for name in ("test", "val", "train"):
            for item in members[cursor: cursor + counts[name]]:
                assigned.append({**item, "split": name})
            cursor += counts[name]

    # Pool tiny strata and allocate them together so the overall ratio holds.
    rng.shuffle(leftovers)
    counts = _allocate(len(leftovers), fractions)
    cursor = 0
    for name in ("test", "val", "train"):
        for item in leftovers[cursor: cursor + counts[name]]:
            assigned.append({**item, "split": name})
        cursor += counts[name]

    return sorted(assigned, key=lambda item: item["ticker"])


def _fingerprint(rows: Iterable[dict[str, str]]) -> str:
    payload = "\n".join(f"{row['ticker']},{row['split']}" for row in sorted(rows, key=lambda r: r["ticker"]))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def write_split(rows: list[dict[str, str]], seed: int, fractions: dict[str, float], gold_path: Path) -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(gold_path, SOURCE_GOLD_PATH)  # freeze the source next to the split
    with SPLIT_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ticker", "sector", "market_label", "split"])
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "fractions": fractions,
        "stratify_by": ["sector", "market_label (Gold volatility_risk, thresholds 3.5/6.0)"],
        "gold_source": str(gold_path.relative_to(PROJECT_ROOT)),
        "fingerprint": _fingerprint(rows),
        "counts": {name: sum(r["split"] == name for r in rows) for name in SPLITS},
        "label_counts": {
            name: dict(Counter(r["market_label"] for r in rows if r["split"] == name)) for name in SPLITS
        },
        "rule": "Train only on 'train'. Select checkpoints/thresholds only on 'val'. Report metrics only on 'test'.",
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def load_split(path: Path = SPLIT_PATH) -> dict[str, str]:
    """Return {TICKER: split}. Raises if the canonical split has not been built."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python3 agents/evaluation/holdout.py build")
    with path.open(encoding="utf-8") as handle:
        return {row["ticker"].upper(): row["split"] for row in csv.DictReader(handle)}


def tickers_for(split: str, path: Path = SPLIT_PATH) -> set[str]:
    return {ticker for ticker, name in load_split(path).items() if name == split}


def _ticker_of(example: dict[str, Any]) -> str:
    for message in example.get("messages", []):
        if message.get("role") != "user":
            continue
        try:
            return str(json.loads(message["content"]).get("ticker", "")).upper()
        except (json.JSONDecodeError, TypeError, AttributeError):
            return ""
    return str(example.get("ticker", "")).upper()


def sanitize_example(example: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Drop any gold_* field from the user prompt (target leakage). Returns (example, n_removed)."""
    removed = 0
    messages = []
    for message in example.get("messages", []):
        if message.get("role") == "user":
            try:
                payload = json.loads(message["content"])
            except (json.JSONDecodeError, TypeError):
                messages.append(message)
                continue
            features = payload.get("features")
            if isinstance(features, dict):
                leaked = [key for key in features if str(key).lower().startswith("gold_")]
                removed += len(leaked)
                for key in leaked:
                    features.pop(key)
            message = {**message, "content": json.dumps(payload, separators=(",", ":"))}
        messages.append(message)
    return {**example, "messages": messages}, removed


def export_jsonl(jsonl_path: Path, name: str, split_path: Path = SPLIT_PATH) -> dict[str, Any]:
    split = load_split(split_path)
    buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLITS}
    unassigned: list[str] = []
    leaked_fields = 0
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        example, removed = sanitize_example(json.loads(line))
        leaked_fields += removed
        ticker = _ticker_of(example)
        bucket = split.get(ticker)
        if bucket is None:
            unassigned.append(ticker)
            continue
        buckets[bucket].append(example)

    out_dir = EVAL_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for bucket, examples in buckets.items():
        with (out_dir / f"{bucket}.jsonl").open("w", encoding="utf-8") as handle:
            for example in examples:
                handle.write(json.dumps(example) + "\n")
    summary = {
        "source": str(jsonl_path),
        "output_dir": str(out_dir),
        "counts": {bucket: len(examples) for bucket, examples in buckets.items()},
        "gold_fields_removed": leaked_fields,
        "unassigned_tickers": unassigned,
    }
    (out_dir / "export_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def split_fingerprint(path: Path = SPLIT_PATH) -> str | None:
    """Short hash identifying the canonical split; recorded in every metrics file."""
    if not path.exists():
        return None
    return _fingerprint({"ticker": t, "split": s} for t, s in load_split(path).items())


def guard_training_rows(rows: list[list[dict[str, Any]]], allow_test: bool = False, path: Path = SPLIT_PATH) -> None:
    """Abort training if any chat row belongs to a val/test ticker of the canonical split.

    ``rows`` is a list of chat ``messages`` lists. Silently skipped when no split exists.
    """
    if allow_test or not path.exists():
        return
    split = load_split(path)
    leaked = sorted({t for t in (_ticker_of({"messages": row}) for row in rows) if split.get(t) in ("val", "test")})
    if leaked:
        raise SystemExit(
            f"Refusing to train: {len(leaked)} val/test tickers found in training data "
            f"(e.g. {', '.join(leaked[:8])}). Train on data/eval/<name>/train.jsonl "
            "or pass --allow-holdout-overlap to override."
        )


def audit_jsonl(jsonl_path: Path, split_path: Path = SPLIT_PATH) -> dict[str, Any]:
    """Report how many val/test tickers appear in a given (training) JSONL."""
    split = load_split(split_path)
    tickers = {_ticker_of(json.loads(line)) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    overlap = {name: sorted(t for t in tickers if split.get(t) == name) for name in ("val", "test")}
    return {
        "file": str(jsonl_path),
        "tickers_in_file": len(tickers),
        "val_overlap": len(overlap["val"]),
        "test_overlap": len(overlap["test"]),
        "clean_for_test_eval": not overlap["test"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Canonical evaluation holdout split.")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="Create data/eval/holdout_split.csv")
    build.add_argument("--gold", default=None, help="Gold table to draw from (default: the frozen source copy)")
    build.add_argument("--seed", type=int, default=DEFAULT_SEED)
    build.add_argument("--force", action="store_true", help="Overwrite an existing split (invalidates prior results).")

    export = sub.add_parser("export", help="Write sanitized train/val/test JSONL for one dataset")
    export.add_argument("--jsonl", required=True)
    export.add_argument("--name", required=True, help="Output folder under data/eval/, e.g. market")

    audit = sub.add_parser("audit", help="Check a training JSONL for val/test ticker overlap")
    audit.add_argument("--jsonl", required=True)

    args = parser.parse_args()
    if args.command == "build":
        rows = build_split(Path(args.gold) if args.gold else None, DEFAULT_FRACTIONS, args.seed)
        if SPLIT_PATH.exists() and not args.force:
            existing = load_split()
            same = existing == {row["ticker"]: row["split"] for row in rows}
            print(f"Split already exists at {SPLIT_PATH} ({'identical' if same else 'DIFFERENT'} to a rebuild).")
            if not same:
                print("Keeping the existing split. Use --force only if you accept invalidating earlier results.")
            return
        write_split(rows, args.seed, DEFAULT_FRACTIONS, Path(args.gold) if args.gold else GOLD_PATH)
        print(MANIFEST_PATH.read_text(encoding="utf-8"))
    elif args.command == "export":
        print(json.dumps(export_jsonl(Path(args.jsonl), args.name), indent=2))
    elif args.command == "audit":
        print(json.dumps(audit_jsonl(Path(args.jsonl)), indent=2))


if __name__ == "__main__":
    main()
