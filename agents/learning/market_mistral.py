"""Rebuild the ledger's market column with the live Mistral 7B LoRA (Hugging Face endpoint).

The original ledger (data/learning/ledger.csv) scores the market agent with the
past-volatility percentile rule. The live app's market agent is the Mistral LoRA,
so a policy learned on the rule cannot read the live score. This script asks the
endpoint for every ledger row, with the exact training-format prompt built from
prices on or before that row's price date, and writes a second ledger whose
market column is what the app's market agent card would have shown on that date:

    model percentile (inverse of the score scale the adapter was trained on),
    blended with the past-volatility percentile when they disagree by more than
    one band (agents/market/live_scoring.py::combine) -> score = 1 + 9 x percentile.

Raw endpoint answers are cached in data/learning/mistral_market_cache.jsonl
(one line per ticker + price date), so an interrupted run resumes without
paying for the same call twice.

Usage:
    python3 -m agents.learning.market_mistral fetch [--workers 8] [--limit N] [--max-minutes M]
    python3 -m agents.learning.market_mistral build      # writes ledger_mistral.csv from the cache

Walk-forward evaluation (agents/learning/walk_forward.py):
    python3 -m agents.learning.market_mistral fetch --dates 2026-01-29 ... --max-minutes 75
    python3 -m agents.learning.market_mistral build --ledger data/learning/ledger_walkforward.csv \
        --out data/learning/ledger_walkforward_mistral.csv

--max-minutes stops asking after M minutes (a hard cap on endpoint cost); rerun to resume.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from agents.learning.ledger import FIELDS, LEARNING_DIR, LEDGER_PATH, read_ledger

CACHE_PATH = LEARNING_DIR / "mistral_market_cache.jsonl"
MISTRAL_LEDGER_PATH = LEARNING_DIR / "ledger_mistral.csv"
EXTRA_FIELDS = ["mistral_raw_score", "mistral_model_pct", "baseline_pct", "market_card_blended"]
CLAIM = "LORA_MODEL_INFERENCE"


def _read_cache() -> dict[tuple[str, str], dict[str, Any]]:
    cache: dict[tuple[str, str], dict[str, Any]] = {}
    if CACHE_PATH.exists():
        for line in CACHE_PATH.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("prediction") is not None:  # failed calls are retried on the next run
                cache[(rec["ticker"], rec["price_date"])] = rec
    return cache


def _ask(ticker: str, price_date: str, url: str, timeout: int, max_tokens: int) -> dict[str, Any]:
    from agents.market.prompt import prompt_for
    from agents.market.remote_client import call_remote

    prompt = prompt_for(ticker, as_of=price_date)
    if not prompt:
        return {"ticker": ticker, "price_date": price_date, "prediction": None, "error": "no price history"}
    for attempt in range(12):
        prediction, raw = call_remote(prompt["messages"], url, timeout=timeout, max_new_tokens=max_tokens, ticker=ticker)
        if prediction is not None or not raw.startswith(
                ("HTTP 503", "HTTP 502", "HTTP 504", "HTTP 409", "HTTP 429", "URLError", "TimeoutError")):
            break
        time.sleep(min(60, 10 * (attempt + 1)))  # endpoint waking from scale-to-zero (409/503), or busy
    return {"ticker": ticker, "price_date": price_date, "prompt_as_of": prompt["as_of_date"],
            "prediction": prediction, "raw": raw[:300]}


def _pairs_for_dates(dates: list[str]) -> set[tuple[str, str]]:
    """(ticker, price_date) for every company with a known outcome on each date, without the ledger."""
    from agents.learning.ledger import outcomes_for
    from agents.market.prompt import load_universe

    universe = load_universe()
    return {(t, o["price_date"]) for d in dates for t, o in outcomes_for(d, universe).items()}


def fetch(workers: int = 8, limit: int | None = None, ledger_path: Path = LEDGER_PATH,
          dates: list[str] | None = None, max_minutes: float | None = None) -> None:
    load_dotenv()
    url = os.getenv("MARKET_LORA_REMOTE_URL", "")
    if not url or not os.getenv("HF_TOKEN"):
        raise SystemExit("MARKET_LORA_REMOTE_URL and HF_TOKEN must be set in .env")
    timeout = int(os.getenv("MARKET_LORA_REMOTE_TIMEOUT", "120"))
    max_tokens = int(os.getenv("MARKET_LORA_MAX_NEW_TOKENS", "48"))

    cache = _read_cache()
    wanted = _pairs_for_dates(dates) if dates else {(r["ticker"], r["price_date"]) for r in read_ledger(ledger_path)}
    todo = sorted(wanted - set(cache))
    if limit:
        todo = todo[:limit]
    print(f"{len(cache)} cached, {len(todo)} to ask", flush=True)
    if not todo:
        return

    lock = threading.Lock()
    started, done, failed = time.monotonic(), 0, 0
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CACHE_PATH.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_ask, t, d, url, timeout, max_tokens) for t, d in todo]
        stopping = False
        for future in as_completed(futures):
            if future.cancelled():
                continue
            rec = future.result()
            with lock:
                handle.write(json.dumps(rec) + "\n")
                handle.flush()
                done += 1
                failed += rec.get("prediction") is None
                if done % 50 == 0 or done == len(todo):
                    rate = (time.monotonic() - started) / done
                    left = (len(todo) - done) * rate / 60
                    print(f"  {done}/{len(todo)}  failed {failed}  {rate:.2f}s each  ~{left:.0f} min left", flush=True)
                if (not stopping and max_minutes is not None
                        and time.monotonic() - started > max_minutes * 60):
                    stopping = True
                    cancelled = sum(f.cancel() for f in futures)
                    print(f"time cap of {max_minutes} min reached: {done} answered, {cancelled} not asked; "
                          "rerun to resume", flush=True)


def build(ledger_path: Path = LEDGER_PATH, out_path: Path = MISTRAL_LEDGER_PATH) -> int:
    """Write ledger_mistral.csv: the ledger with the market column replaced by the app's Mistral card score."""
    from agents.market import live_scoring
    from agents.market.labels import label_from_percentile, score_from_percentile
    from agents.market.remote_client import extract_json

    load_dotenv()  # MARKET_LORA_SCORE_SCHEME must match the app's
    cache = _read_cache()
    rows = read_ledger(ledger_path)
    written = missing = 0
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS + EXTRA_FIELDS)
        writer.writeheader()
        for row in rows:
            rec = cache.get((row["ticker"], row["price_date"]))
            out = {**row, **{k: "" for k in EXTRA_FIELDS}}
            pred = (rec or {}).get("prediction") or {}
            if "market_risk_score" not in pred and "risk_score" not in pred and rec:
                pred = extract_json(rec.get("raw", "")) or {}  # re-parse answers cached before the parser fix
            raw_score = pred.get("market_risk_score", pred.get("risk_score"))
            try:
                raw_score = min(10.0, max(1.0, float(raw_score)))
            except (TypeError, ValueError):
                raw_score = None
            # The rule's percentile is the ledger's own market score (score = 1 + 9 x pct).
            baseline_pct = None if row.get("market_score") in ("", None) else (float(row["market_score"]) - 1) / 9
            if raw_score is None:
                missing += 1
                out.update({"market_score": "", "market_label": "UNAVAILABLE", "market_confidence": "",
                            "market_claim": "NO_DATA"})
            else:
                model_pct = live_scoring.model_percentile(raw_score)
                final = live_scoring.combine(model_pct, baseline_pct)
                out.update({
                    "market_score": score_from_percentile(final["percentile"]),
                    "market_label": label_from_percentile(final["percentile"]),
                    "market_confidence": 0.55 if final["calibration_applied"] else 0.65,
                    "market_claim": CLAIM,
                    "mistral_raw_score": raw_score,
                    "mistral_model_pct": round(model_pct, 4),
                    "baseline_pct": "" if baseline_pct is None else round(baseline_pct, 4),
                    "market_card_blended": final["calibration_applied"],
                })
            writer.writerow(out)
            written += 1
    print(f"wrote {written} rows to {out_path} ({missing} without a Mistral answer)")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--workers", type=int, default=8)
    f.add_argument("--limit", type=int)
    f.add_argument("--ledger", type=Path, default=LEDGER_PATH)
    f.add_argument("--dates", nargs="+", help="ask for these as-of dates directly (no ledger needed)")
    f.add_argument("--max-minutes", type=float, help="stop asking after this many minutes (cost cap)")
    b = sub.add_parser("build")
    b.add_argument("--ledger", type=Path, default=LEDGER_PATH)
    b.add_argument("--out", type=Path, default=MISTRAL_LEDGER_PATH)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.workers, args.limit, args.ledger, args.dates, args.max_minutes)
    else:
        build(args.ledger, args.out)


if __name__ == "__main__":
    main()
