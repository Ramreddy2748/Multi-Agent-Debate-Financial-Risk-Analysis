"""Build point-in-time market examples whose target is FUTURE realized volatility.

Why
---
The legacy market target (Gold ``volatility_risk``) is a formula of the same
trailing volatility the model sees, so a model can score well by copying a
formula without predicting anything. Here the target is what actually happened
next: annualized realized volatility over the ``HORIZON_DAYS`` trading days
AFTER the as-of date. Features use only data available on the as-of date.

Prompts are produced by ``agents.market.prompt.prompt_for`` -- the same function
the live app uses -- so training, evaluation and serving see identical inputs.

Design (all choices are recorded in data/eval/market_forward/manifest.json)
------
* Calendar: the majority Silver trading calendar (tickers on a shifted calendar
  only contribute on dates they actually have).
* Time split: train/val rows use early as-of dates whose forward windows end
  before the test as-of date; test rows use one later as-of date. Test is
  therefore out-of-sample in BOTH tickers (holdout_split.csv) and time.
  A secondary ``test_same_period.jsonl`` holds the same test tickers at the
  train-period dates: unseen companies, but a period the model trained on.
* Labels: scheme ``ff_30_40_30_v2`` (see agents/market/labels.py for the
  definition and citations). Each company's forward vol is ranked against the
  TRAIN tickers on the same as-of date; LOW = bottom 30%, MODERATE = middle 40%,
  HIGH = top 30% (Fama & French 1993 breakpoints). Score = 1 + 9 * percentile.
* The assistant target is only {market_risk_score, market_risk_label}. Ground
  truth details (forward_vol_pct, percentile, as_of_date, horizon) live in each
  row's ``meta`` field, which training ignores.

Usage
-----
    python3 agents/evaluation/build_forward_targets.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from agents.evaluation.holdout import load_split, split_fingerprint  # noqa: E402
from agents.market.labels import (  # noqa: E402
    CITATIONS,
    HIGH_MIN_PCT,
    LOW_MAX_PCT,
    SCHEME,
    label_from_percentile,
    label_from_score,
    percentile,
    score_from_percentile,
)
from agents.market.prompt import (  # noqa: E402,F401  (re-exported for tests)
    DEFAULT_SILVER_DIR,
    HORIZON_DAYS,
    LOOKBACK_ROWS,
    PROMPT_VERSION,
    assistant_message,
    forward_vol,
    load_universe,
    market_returns,
    point_in_time_rows,
    prompt_for,
)

OUT_DIR = PROJECT_ROOT / "data" / "eval" / "market_forward"


def _label(score: float) -> str:
    """Label for a v2-scale score (kept for tests and callers)."""
    return label_from_score(score)


def _percentile_score(value: float, reference: list[float]) -> float:
    """v2 score (1 + 9 * percentile) of ``value`` within the sorted reference."""
    return score_from_percentile(percentile(value, reference))


def majority_calendar(prices: dict[str, list[dict[str, str]]]) -> list[str]:
    signature = Counter((rows[0]["date"], rows[-1]["date"], len(rows)) for rows in prices.values())
    (start, end, _), _ = signature.most_common(1)[0]
    return sorted({row["date"] for rows in prices.values() for row in rows if start <= row["date"] <= end})


def main() -> None:
    parser = argparse.ArgumentParser(description="Build forward-realized-volatility market eval data.")
    parser.add_argument("--train-asof-index", type=int, nargs="+", default=[60, 90, 120])
    parser.add_argument("--test-asof-index", type=int, default=190)
    args = parser.parse_args()

    silver_dir = str(DEFAULT_SILVER_DIR)
    split = load_split()
    prices = load_universe(silver_dir)
    calendar = majority_calendar(prices)
    mkt = market_returns(silver_dir)

    train_idx = sorted(args.train_asof_index)
    if train_idx[-1] + HORIZON_DAYS > args.test_asof_index:
        raise SystemExit("Train forward windows overlap the test as-of date; choose earlier train dates.")
    if args.test_asof_index + HORIZON_DAYS >= len(calendar):
        raise SystemExit(f"Test as-of index too late: calendar has {len(calendar)} dates.")

    plan = [(calendar[i], "train_period") for i in train_idx] + [(calendar[args.test_asof_index], "test_period")]
    # test             = unseen tickers AND unseen period  (primary, report this)
    # test_same_period = unseen tickers, train-period dates (secondary, larger n)
    buckets: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": [], "test_same_period": []}
    skipped: Counter = Counter()
    date_meta = {}

    for as_of, period in plan:
        # Reference distribution = TRAIN tickers on this date (defines cut-points).
        reference = sorted(
            v for t, rows in prices.items() if split.get(t) == "train"
            and point_in_time_rows(rows, as_of, LOOKBACK_ROWS, mkt) is not None
            and (v := forward_vol(rows, as_of)) is not None
        )
        # Breakpoint volatilities: the forward vol at the 30th / 70th percentile of the reference.
        cuts = (reference[int(LOW_MAX_PCT * len(reference))], reference[int(HIGH_MIN_PCT * len(reference))])
        position = calendar.index(as_of)
        date_meta[as_of] = {
            "period": period,
            "reference_train_tickers": len(reference),
            "breakpoints_vol_pct_30_70": [round(c * 100, 2) for c in cuts],
            "forward_window": [calendar[position + 1], calendar[position + HORIZON_DAYS]],
        }

        for ticker, rows in prices.items():
            bucket = split.get(ticker)
            if bucket is None:
                skipped["not_in_split"] += 1
                continue
            if period == "test_period" and bucket != "test":
                continue  # train/val tickers never appear at the test date
            if period == "train_period" and bucket == "test":
                bucket = "test_same_period"
            prompt = prompt_for(ticker, rows=rows, as_of=as_of, silver_dir=silver_dir)
            target = forward_vol(rows, as_of)
            if prompt is None or target is None:
                skipped[f"insufficient_history@{as_of}"] += 1
                continue
            pct = percentile(target, reference)
            buckets[bucket].append({
                "messages": prompt["messages"] + [
                    assistant_message(score_from_percentile(pct), label_from_percentile(pct))],
                "meta": {
                    "ticker": ticker,
                    "as_of_date": as_of,
                    "period": period,
                    "forward_vol_pct": round(target * 100, 3),
                    "percentile": round(pct, 4),
                    "label_scheme": SCHEME,
                    "horizon_days": HORIZON_DAYS,
                    "prompt_version": PROMPT_VERSION,
                },
            })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for bucket, rows in buckets.items():
        with (OUT_DIR / f"{bucket}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")

    def labels(rows: list[dict[str, Any]]) -> dict[str, int]:
        return dict(Counter(json.loads(r["messages"][2]["content"])["market_risk_label"] for r in rows))

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "target": f"annualized realized volatility over the next {HORIZON_DAYS} trading days",
        "label_scheme": SCHEME,
        "label_rule": "percentile of forward vol among train tickers on the same date; "
                      "LOW <= 30th, MODERATE 30th-70th, HIGH > 70th (Fama-French 30/40/30); score = 1 + 9 * percentile",
        "citations": CITATIONS,
        "prompt_version": PROMPT_VERSION,
        "lookback_rows": LOOKBACK_ROWS,
        "horizon_days": HORIZON_DAYS,
        "calendar": [calendar[0], calendar[-1], len(calendar)],
        "as_of_dates": date_meta,
        "point_in_time_fixes": [
            "beta recomputed vs equal-weighted universe over the lookback (Silver beta is an end-of-period snapshot)",
            "price_vs_52w_high_pct recomputed vs running max close up to as-of (Silver 52w_high is an end-of-period snapshot)",
        ],
        "holdout_fingerprint": split_fingerprint(),
        "counts": {bucket: len(rows) for bucket, rows in buckets.items()},
        "label_counts": {bucket: labels(rows) for bucket, rows in buckets.items()},
        "skipped": dict(skipped),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
