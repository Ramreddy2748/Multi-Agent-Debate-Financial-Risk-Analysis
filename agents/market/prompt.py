"""Single source of truth for the market LoRA prompt (training, evaluation AND serving).

A fine-tuned model only performs as evaluated if it is served the exact prompt
format it was trained on. Every producer of a market-model prompt must call
``prompt_for`` here:

* agents/evaluation/build_forward_targets.py   (training / val / test JSONL)
* agents/market/evaluate_lora.py               (sends the stored messages)
* agents/orchestrator/critic_agent.py          (live app, local and remote)
* deployment/modal_market_endpoint.py          (uses the messages it receives)

Features are point-in-time: computed from the last ``LOOKBACK_ROWS`` price rows
up to the as-of date, with ``beta`` and the 52-week-high gap recomputed from
past prices (Silver stores those two as end-of-period snapshots).
"""

from __future__ import annotations

import csv
import glob
import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from agents.market.rule_based import MarketAgent

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SILVER_DIR = PROJECT_ROOT / "data" / "silver"
GOLD_PATH = PROJECT_ROOT / "data" / "gold" / "gold_risk_scores_ALL.csv"

PROMPT_VERSION = "market_pit_v1"
FEATURE_SCHEMA = "market_point_in_time_v1"
SYSTEM_PROMPT = "You are a market volatility risk analyst. Return strict JSON."
LOOKBACK_ROWS = 60
HORIZON_DAYS = 60
# Short target so generation fits small token budgets (48 tokens is plenty).
OUTPUT_FORMAT = {"market_risk_score": "float 1-10", "market_risk_label": "LOW|MODERATE|HIGH"}


def _f(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def ann_vol(returns: list[float]) -> float | None:
    if len(returns) < 10:
        return None
    mean = sum(returns) / len(returns)
    var = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
    return math.sqrt(var) * math.sqrt(252)


def read_prices(path: str | Path) -> list[dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if _f(row.get("close"))]
    return sorted(rows, key=lambda row: row["date"])


@lru_cache(maxsize=4)
def load_universe(silver_dir: str = str(DEFAULT_SILVER_DIR)) -> dict[str, list[dict[str, str]]]:
    prices = {}
    for path in sorted(glob.glob(os.path.join(silver_dir, "silver_prices_*.csv"))):
        ticker = os.path.basename(path)[len("silver_prices_"):-4].upper()
        rows = read_prices(path)
        if rows:
            prices[ticker] = rows
    return prices


@lru_cache(maxsize=4)
def market_returns(silver_dir: str = str(DEFAULT_SILVER_DIR)) -> dict[str, float]:
    """Equal-weighted universe daily return per date (point-in-time market proxy for beta)."""
    sums: dict[str, list[float]] = {}
    for rows in load_universe(silver_dir).values():
        for row in rows:
            value = _f(row.get("daily_return"))
            if value is not None:
                sums.setdefault(row["date"], []).append(value)
    return {date: sum(v) / len(v) for date, v in sums.items() if len(v) >= 50}


@lru_cache(maxsize=1)
def _gold_sectors() -> dict[str, str]:
    if not GOLD_PATH.exists():
        return {}
    with GOLD_PATH.open(encoding="utf-8") as handle:
        return {row["ticker"].upper(): row.get("sector") or "Unknown" for row in csv.DictReader(handle)}


def sector_for(ticker: str) -> str:
    return _gold_sectors().get(ticker.upper(), "Unknown")


def point_in_time_rows(rows: list[dict[str, str]], as_of: str, lookback: int, mkt: dict[str, float]) -> list[dict[str, str]] | None:
    """Last ``lookback`` rows ending exactly on ``as_of`` with snapshot columns recomputed."""
    history = [row for row in rows if row["date"] <= as_of]
    if not history or history[-1]["date"] != as_of or len(history) < lookback:
        return None
    window = [dict(row) for row in history[-lookback:]]

    stock, market = [], []
    for row in window:
        r = _f(row.get("daily_return"))
        if r is not None and row["date"] in mkt:
            stock.append(r)
            market.append(mkt[row["date"]])
    beta = 1.0
    if len(stock) >= 20:
        ms, mm = sum(stock) / len(stock), sum(market) / len(market)
        cov = sum((a - ms) * (b - mm) for a, b in zip(stock, market))
        var = sum((b - mm) ** 2 for b in market)
        beta = cov / var if var else 1.0

    running_high, highs = 0.0, {}
    for row in history:
        running_high = max(running_high, _f(row["close"]) or 0.0)
        highs[row["date"]] = running_high
    for row in window:
        close = _f(row["close"]) or 0.0
        high = highs[row["date"]]
        row["beta"] = str(beta)
        row["52w_high"] = str(high)
        row["price_vs_52w_high_pct"] = str((close - high) / high * 100 if high else 0.0)
    return window


def forward_vol(rows: list[dict[str, str]], as_of: str, horizon: int = HORIZON_DAYS) -> float | None:
    future = [row for row in rows if row["date"] > as_of][:horizon]
    if len(future) < horizon:
        return None
    return ann_vol([v for v in (_f(row.get("daily_return")) for row in future) if v is not None])


def build_messages(ticker: str, as_of: str | None, features: dict[str, Any], evidence: list[str]) -> list[dict[str, str]]:
    user = {
        "ticker": ticker.upper(),
        "as_of_date": as_of,
        "task": f"Assess market volatility risk over the next {HORIZON_DAYS} trading days.",
        "feature_schema": FEATURE_SCHEMA,
        "features": features,
        "evidence": evidence,
        "output_format": OUTPUT_FORMAT,
        "output_rules": [
            "Return strict JSON only.",
            "Use only the point-in-time market features provided.",
            "Classify forward volatility risk as LOW, MODERATE, or HIGH relative to the universe.",
        ],
    }
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(user, separators=(",", ":"))},
    ]


def assistant_message(score: float, label: str) -> dict[str, str]:
    return {"role": "assistant", "content": json.dumps(
        {"market_risk_score": round(float(score), 2), "market_risk_label": label}, separators=(",", ":"))}


def prompt_for(
    ticker: str,
    rows: list[dict[str, str]] | None = None,
    as_of: str | None = None,
    silver_dir: str | Path = DEFAULT_SILVER_DIR,
    lookback: int = LOOKBACK_ROWS,
) -> dict[str, Any] | None:
    """Build the model prompt for ``ticker`` at ``as_of`` (default: latest price date).

    Returns {"messages", "features", "evidence", "as_of_date", "prompt_version"} or
    None when there is not enough history.
    """
    ticker = ticker.upper()
    silver_dir = str(silver_dir)
    if rows is None:
        rows = load_universe(silver_dir).get(ticker) or read_prices(os.path.join(silver_dir, f"silver_prices_{ticker}.csv"))
    if not rows:
        return None
    as_of = as_of or rows[-1]["date"]
    window = point_in_time_rows(rows, as_of, lookback, market_returns(silver_dir))
    if window is None:
        return None
    _, features, evidence = MarketAgent()._market_score(window)  # pylint: disable=protected-access
    features = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in features.items()}
    features["sector"] = sector_for(ticker)
    return {
        "messages": build_messages(ticker, as_of, features, evidence),
        "features": features,
        "evidence": evidence,
        "as_of_date": as_of,
        "prompt_version": PROMPT_VERSION,
    }
