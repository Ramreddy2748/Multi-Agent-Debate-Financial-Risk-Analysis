"""Live market-risk scoring with the evaluated label scheme (agents/market/labels.py).

The app labels market risk exactly as the evaluation does:

* Reference universe: the TRAIN companies of data/eval/holdout_split.csv, each at
  its latest price date on or before the company's as-of date.
* Baseline percentile: the company's point-in-time 60-day annualized volatility
  ranked within that universe. This "past volatility" baseline scored best on
  percentile error in data/reports/market_model_comparison.md, so it is the
  fallback when no model is available and the cross-check for model outputs.
* Model percentile: a LoRA's 1-10 score converted back to a percentile with the
  exact inverse of the scale it was trained on (``MARKET_LORA_SCORE_SCHEME``:
  ``v1`` for adapters trained before the 30/40/30 switch, ``v2`` after).
* Label: Fama-French 30/40/30 on the percentile; score = 1 + 9 * percentile.
"""

from __future__ import annotations

import os
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

from agents.market.labels import (
    SCHEME,
    label_from_percentile,
    percentile,
    percentile_from_score,
    score_from_percentile,
    v1_percentile_from_score,
)
from agents.market.prompt import DEFAULT_SILVER_DIR, load_universe, prompt_for

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_PATH = PROJECT_ROOT / "data" / "eval" / "holdout_split.csv"
# Model and baseline disagreeing by more than this many percentile points
# (0.30 = a whole LOW or HIGH band) triggers a blended, lower-confidence answer.
GUARD_GAP = 0.30
# Reference companies must have a price within this many calendar days of the as-of date.
MAX_STALE_DAYS = 7
INVERSE = {"v1": v1_percentile_from_score, "v2": percentile_from_score}


def score_scheme() -> str:
    scheme = os.getenv("MARKET_LORA_SCORE_SCHEME", "v1").strip().lower()
    return scheme if scheme in INVERSE else "v1"


@lru_cache(maxsize=1)
def _reference_tickers() -> frozenset[str]:
    import csv

    if not SPLIT_PATH.exists():
        return frozenset()
    with SPLIT_PATH.open(encoding="utf-8") as handle:
        return frozenset(row["ticker"].upper() for row in csv.DictReader(handle) if row["split"] == "train")


@lru_cache(maxsize=8)
def reference_volatilities(as_of: str, silver_dir: str = str(DEFAULT_SILVER_DIR)) -> tuple[float, ...]:
    """Sorted point-in-time volatilities of the reference companies on or before ``as_of``."""
    universe = load_universe(silver_dir)
    tickers = _reference_tickers() or frozenset(universe)
    values = []
    for ticker in tickers:
        rows = universe.get(ticker)
        if not rows:
            continue
        dates = [row["date"] for row in rows if row["date"] <= as_of]
        if not dates or (date.fromisoformat(as_of) - date.fromisoformat(dates[-1])).days > MAX_STALE_DAYS:
            continue  # no price close to as_of (e.g. a ticker whose data ends months earlier)
        built = prompt_for(ticker, rows=rows, as_of=dates[-1], silver_dir=silver_dir)
        if built and built["features"].get("annualized_volatility") is not None:
            values.append(float(built["features"]["annualized_volatility"]))
    return tuple(sorted(values))


def volatility_percentile(ticker: str, silver_dir: str | Path = DEFAULT_SILVER_DIR,
                          prompt: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Baseline: the company's past-60-day volatility percentile in the reference universe."""
    silver_dir = str(silver_dir)
    prompt = prompt or prompt_for(ticker, silver_dir=silver_dir)
    if not prompt:
        return None
    reference = reference_volatilities(prompt["as_of_date"], silver_dir)
    aligned = False
    if len(reference) < 30:
        # The company's prices run past the rest of the universe (e.g. one refreshed file).
        # Rank it on the universe's latest common date so both sides use the same window.
        common = universe_latest_date(prompt["as_of_date"], silver_dir)
        if common is None:
            return None
        prompt = prompt_for(ticker, as_of=common, silver_dir=silver_dir)
        if not prompt:
            return None
        reference = reference_volatilities(common, silver_dir)
        aligned = True
        if len(reference) < 30:
            return None
    vol = float(prompt["features"]["annualized_volatility"])
    pct = percentile(vol, list(reference))
    return {
        "percentile": pct,
        "annualized_volatility": vol,
        "as_of_date": prompt["as_of_date"],
        "aligned_to_universe_date": aligned,
        "reference_companies": len(reference),
    }


@lru_cache(maxsize=8)
def universe_latest_date(on_or_before: str, silver_dir: str = str(DEFAULT_SILVER_DIR)) -> str | None:
    """Most common last price date across the universe, not after ``on_or_before``."""
    from collections import Counter

    last_dates = Counter()
    for rows in load_universe(silver_dir).values():
        dates = [row["date"] for row in rows if row["date"] <= on_or_before]
        if dates:
            last_dates[dates[-1]] += 1
    return last_dates.most_common(1)[0][0] if last_dates else None


def model_percentile(raw_score: float, scheme: str | None = None) -> float:
    return INVERSE[scheme or score_scheme()](float(raw_score))


def combine(model_pct: float | None, baseline_pct: float | None) -> dict[str, Any]:
    """Final percentile, label and score; blends when model and baseline disagree by a whole band."""
    if model_pct is None and baseline_pct is None:
        raise ValueError("need a model or baseline percentile")
    if model_pct is None:
        pct, calibrated = baseline_pct, False
    elif baseline_pct is None:
        pct, calibrated = model_pct, False
    else:
        calibrated = abs(model_pct - baseline_pct) > GUARD_GAP
        pct = (model_pct + baseline_pct) / 2 if calibrated else model_pct
    return {
        "percentile": round(pct, 4),
        "risk_label": label_from_percentile(pct),
        "risk_score": score_from_percentile(pct),
        "calibration_applied": calibrated,
        "label_scheme": SCHEME,
    }
