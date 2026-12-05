"""Prediction ledger for the self-improving critic.

Every row is one company on one as-of date:

* the four specialists' point-in-time scores (each agent sees only data dated on
  or before ``as_of``: price history, news ``published_at``, EDGAR ``filed``,
  Macro v2 forecasts), and
* what actually happened over the next 60 trading days, the outcome the learner
  is judged against.

Outcome ("realized risk"), cross-sectional within each as-of date:
    vol_pct  = percentile of forward 60-day annualized realized volatility
    dd_pct   = percentile of forward 60-day maximum drawdown
    target   = percentile rank of (vol_pct + dd_pct) / 2
    label    = Fama-French 30/40/30 on target (agents/market/labels.py)

Volatility measures total risk (Andersen et al. 2003); maximum drawdown measures
realized downside loss (Magdon-Ismail & Atiya 2004; downside risk is priced
separately from volatility: Ang, Chen & Xing 2006, RFS 19(4)). They are averaged
with equal, untuned weights.

Dates: the learner only sees dates whose forward window ends before the
evaluation test date (2026-07-09), so nothing it learns overlaps the test
period. ``TEST_DATE`` rows are written for reporting only.

Usage:
    python3 -m agents.learning.ledger build            # resumable; a few hours (FinBERT)
    python3 -m agents.learning.ledger build --dates 2026-07-09 --tickers AAPL SO
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from datetime import date
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEARNING_DIR = PROJECT_ROOT / "data" / "learning"
LEDGER_PATH = LEARNING_DIR / "ledger.csv"
UNIVERSE_PATH = PROJECT_ROOT / "data" / "gold" / "ticker_universe.csv"

LEARN_DATES = ("2026-01-15", "2026-02-13", "2026-03-16", "2026-04-09")
# Walk-forward evaluation: about every two weeks from the first date with news coverage
# (news starts Dec 2025) to the last date whose 60-trading-day outcome is in the price data
# (silver prices end 2026-10-02, so 2026-07-09 is the last date with a full forward window).
WALK_FORWARD_DATES = ("2026-01-15", "2026-01-29", "2026-02-13", "2026-02-26", "2026-03-16", "2026-03-30",
                      "2026-04-09", "2026-04-23", "2026-05-07", "2026-05-21", "2026-06-04", "2026-06-18",
                      "2026-07-09")
TEST_DATE = "2026-07-09"
HORIZON_DAYS = 60
MAX_STALE_DAYS = 7
TARGET = "forward_60d_vol_and_drawdown_v1"

AGENTS = {
    "fundamental": "Fundamental Agent",
    "market": "Market + Volatility Agent",
    "sentiment": "Sentiment Agent",
    "macro": "Macro-Economic Agent",
}
AGENT_FIELDS = [f"{key}_{field}" for key in AGENTS for field in ("score", "label", "confidence", "claim")]
OUTCOME_FIELDS = ["fwd_vol", "fwd_dd", "vol_pct", "dd_pct", "target_pct", "target_label"]
FIELDS = ["ticker", "sector", "split", "as_of", "price_date", "purpose"] + AGENT_FIELDS + OUTCOME_FIELDS


# ── outcomes ────────────────────────────────────────────────────────────────

def _aligned_date(rows: list[dict[str, str]], as_of: str) -> str | None:
    dates = [row["date"] for row in rows if row["date"] <= as_of]
    if not dates or (date.fromisoformat(as_of) - date.fromisoformat(dates[-1])).days > MAX_STALE_DAYS:
        return None
    return dates[-1]


def forward_outcome(rows: list[dict[str, str]], as_of: str, horizon: int = HORIZON_DAYS) -> dict[str, float] | None:
    """Forward realized volatility and max drawdown over the next ``horizon`` trading rows."""
    from agents.market.prompt import _f, ann_vol

    start = [row for row in rows if row["date"] <= as_of]
    future = [row for row in rows if row["date"] > as_of][:horizon]
    if not start or len(future) < horizon:
        return None
    returns = [v for v in (_f(row.get("daily_return")) for row in future) if v is not None]
    vol = ann_vol(returns)
    closes = [_f(start[-1]["close"])] + [_f(row["close"]) for row in future]
    closes = [c for c in closes if c]
    peak, drawdown = closes[0], 0.0
    for close in closes:
        peak = max(peak, close)
        drawdown = max(drawdown, 1.0 - close / peak)
    if vol is None:
        return None
    return {"fwd_vol": vol, "fwd_dd": drawdown, "window_end": future[-1]["date"]}


def _rank_pct(values: dict[str, float]) -> dict[str, float]:
    """Mid-rank percentile in (0, 1)."""
    ordered = sorted(values.items(), key=lambda kv: kv[1])
    result: dict[str, float] = {}
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1][1] == ordered[i][1]:
            j += 1
        pct = ((i + j) / 2 + 0.5) / len(ordered)
        for k in range(i, j + 1):
            result[ordered[k][0]] = pct
        i = j + 1
    return result


def outcomes_for(as_of: str, universe: dict[str, list[dict[str, str]]]) -> dict[str, dict[str, Any]]:
    from agents.market.labels import label_from_percentile

    raw = {}
    for ticker, rows in universe.items():
        aligned = _aligned_date(rows, as_of)
        if aligned is None:
            continue
        outcome = forward_outcome(rows, aligned)
        if outcome:
            raw[ticker] = {**outcome, "price_date": aligned}
    if not raw:
        return {}
    vol_pct = _rank_pct({t: o["fwd_vol"] for t, o in raw.items()})
    dd_pct = _rank_pct({t: o["fwd_dd"] for t, o in raw.items()})
    target = _rank_pct({t: (vol_pct[t] + dd_pct[t]) / 2 for t in raw})
    return {
        t: {**o, "vol_pct": vol_pct[t], "dd_pct": dd_pct[t], "target_pct": target[t],
            "target_label": label_from_percentile(target[t])}
        for t, o in raw.items()
    }


# ── point-in-time agent scores ──────────────────────────────────────────────

def _score_of(output: dict[str, Any] | None) -> float | None:
    if not output:
        return None
    value = output.get("risk_score", output.get("macro_risk_score"))
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def agent_scores(ticker: str, company: str, sector: str, price_date: str) -> dict[str, Any]:
    """Run each specialist exactly as the app does, restricted to data known on ``price_date``."""
    from agents.macro.agent import run_macro_agent
    from agents.market.labels import label_from_percentile, score_from_percentile
    from agents.market.live_scoring import volatility_percentile
    from agents.market.prompt import prompt_for
    from agents.orchestrator.critic_agent import run_fundamental_agent
    from agents.sentiment.finbert import run_sentiment_agent

    outputs: dict[str, dict[str, Any] | None] = {}
    try:
        outputs["fundamental"] = run_fundamental_agent(ticker, company_name=company, as_of=price_date)
    except Exception as exc:  # record the failure, keep going
        outputs["fundamental"] = {"claim_type": f"ERROR:{type(exc).__name__}"}

    prompt = prompt_for(ticker, as_of=price_date)
    baseline = volatility_percentile(ticker, prompt=prompt) if prompt else None
    if baseline:
        pct = baseline["percentile"]
        outputs["market"] = {"risk_score": score_from_percentile(pct), "risk_label": label_from_percentile(pct),
                             "confidence": 0.8, "claim_type": "MARKET_VOLATILITY_PERCENTILE"}
    else:
        outputs["market"] = None

    try:
        outputs["sentiment"] = run_sentiment_agent(ticker, company_name=company, as_of=price_date)
    except Exception as exc:
        outputs["sentiment"] = {"claim_type": f"ERROR:{type(exc).__name__}"}

    try:
        outputs["macro"] = run_macro_agent(ticker, sector=sector or "General", company_name=company, as_of=price_date)
    except Exception as exc:
        outputs["macro"] = {"claim_type": f"ERROR:{type(exc).__name__}"}

    row: dict[str, Any] = {}
    for key, output in outputs.items():
        score = _score_of(output)
        row[f"{key}_score"] = "" if score is None else round(score, 4)
        row[f"{key}_label"] = (output or {}).get("risk_label", "") if score is not None else "UNAVAILABLE"
        row[f"{key}_confidence"] = (output or {}).get("confidence", "")
        row[f"{key}_claim"] = (output or {}).get("claim_type", "") if output else "NO_DATA"
    return row


# ── build ───────────────────────────────────────────────────────────────────

def read_ledger(path: Path = LEDGER_PATH) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _universe_meta() -> dict[str, dict[str, str]]:
    with UNIVERSE_PATH.open(newline="", encoding="utf-8") as handle:
        return {row["ticker"].upper(): row for row in csv.DictReader(handle)}


def build(dates: list[str], tickers: list[str] | None = None, path: Path = LEDGER_PATH,
          walk_forward: bool = False) -> int:
    """Append ledger rows. ``walk_forward`` writes to a separate ledger for the walk-forward
    evaluation (agents/learning/walk_forward.py), where every date is both a test date and,
    once its outcome is known, a learning date; the fixed-test overlap guard does not apply."""
    from agents.evaluation.holdout import load_split
    from agents.market.prompt import load_universe

    universe = load_universe()
    meta = _universe_meta()
    split = load_split()
    done = {(row["ticker"], row["as_of"]) for row in read_ledger(path)}
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    written = 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for as_of in dates:
            outcomes = outcomes_for(as_of, universe)
            ends = sorted(o["window_end"] for o in outcomes.values())
            purpose = "walk_forward" if walk_forward else ("report" if as_of == TEST_DATE else "learn")
            if purpose == "learn" and ends and ends[len(ends) // 2] >= TEST_DATE:
                raise SystemExit(f"{as_of}: forward window ends {ends[len(ends) // 2]}, overlapping the test period")
            wanted = sorted(outcomes) if not tickers else [t.upper() for t in tickers if t.upper() in outcomes]
            print(f"{as_of}: {len(wanted)} companies with a known outcome ({purpose})", flush=True)
            started = time.monotonic()
            for i, ticker in enumerate(wanted, start=1):
                if (ticker, as_of) in done:
                    continue
                info = meta.get(ticker, {})
                outcome = outcomes[ticker]
                row = {
                    "ticker": ticker, "sector": info.get("sector", ""), "split": split.get(ticker, "unassigned"),
                    "as_of": as_of, "price_date": outcome["price_date"], "purpose": purpose,
                    **agent_scores(ticker, info.get("company", ticker), info.get("sector", ""), outcome["price_date"]),
                    **{k: (round(outcome[k], 6) if isinstance(outcome[k], float) else outcome[k]) for k in OUTCOME_FIELDS},
                }
                writer.writerow(row)
                handle.flush()
                written += 1
                if i % 25 == 0:
                    rate = (time.monotonic() - started) / max(written, 1)
                    print(f"  {as_of} {i}/{len(wanted)} ({rate:.1f}s per company)", flush=True)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--dates", nargs="+", default=list(LEARN_DATES) + [TEST_DATE])
    parser.add_argument("--tickers", nargs="*")
    parser.add_argument("--ledger", type=Path, default=LEDGER_PATH)
    parser.add_argument("--walk-forward", action="store_true",
                        help="separate ledger for the walk-forward evaluation (no fixed-test overlap guard)")
    args = parser.parse_args()
    if args.walk_forward and args.ledger == LEDGER_PATH:
        raise SystemExit("--walk-forward needs its own --ledger, e.g. data/learning/ledger_walkforward.csv")
    count = build(args.dates, args.tickers, args.ledger, walk_forward=args.walk_forward)
    print(f"wrote {count} ledger rows to {args.ledger}")


if __name__ == "__main__":
    main()
