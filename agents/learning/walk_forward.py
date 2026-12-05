"""Walk-forward evaluation of the self-improving critic: recent-window vs all-history learning.

For every test date t, each variant learns only from ledger dates whose 60-trading-day outcome
was already known on t (Tashman 2000, rolling-origin evaluation), using TRAIN companies only,
and is scored on the VAL + TEST companies at t: unseen companies in an unseen future period.

Variants
    current     fixed weights 35/25/15/25 (the current critic's formula)
    all         learn from every known date
    last_3m     learn from known dates within 3 months of the newest known date
    last_2m     ... 2 months
    last_1m     ... 1 month
A short window adapts faster to a changed market but uses less data; which wins is an empirical
question (Pesaran & Timmermann 2007; concept drift: Gama et al. 2014).

Comparison across test dates: Diebold-Mariano test on the per-date metric differences
(Diebold & Mariano 1995) with the Harvey-Leybourne-Newbold small-sample correction (1997) and a
Newey-West variance, because neighbouring test dates have overlapping 60-day outcome windows.

Usage:
    python3 -m agents.learning.walk_forward --ledger data/learning/ledger_walkforward_mistral.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from agents.learning import policy as pol
from agents.learning.ledger import AGENTS, HORIZON_DAYS, LEARNING_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT_ROOT / "data" / "reports"
CALENDAR_SOURCE = PROJECT_ROOT / "data" / "silver" / "silver_prices_AAPL.csv"
WINDOWS = {"all": None, "last_3m": 91, "last_2m": 61, "last_1m": 30}
METRICS = ("spearman", "rank_mae_pts", "accuracy", "macro_f1")
HIGHER_IS_BETTER = {"spearman": True, "rank_mae_pts": False, "accuracy": True, "macro_f1": True}
MIN_TRAIN_ROWS = 150


def _calendar() -> list[str]:
    with CALENDAR_SOURCE.open(newline="", encoding="utf-8") as handle:
        return [row["date"][:10] for row in csv.DictReader(handle)]


def known_dates(test_date: str, dates: list[str], calendar: list[str]) -> list[str]:
    """Ledger dates whose 60-trading-day outcome window closed on or before ``test_date``."""
    index = {d: i for i, d in enumerate(calendar)}

    def pos(d: str) -> int:  # last trading day on or before d
        return max(i for c, i in index.items() if c <= d)

    t = pos(test_date)
    return [d for d in dates if d < test_date and pos(d) + HORIZON_DAYS <= t]


def window(known: list[str], days: int | None) -> list[str]:
    if days is None or not known:
        return list(known)
    newest = date.fromisoformat(max(known))
    return [d for d in known if date.fromisoformat(d) >= newest - timedelta(days=days)]


def fit(rows: list[dict[str, Any]], ridge: float | None = None) -> dict[str, Any]:
    if ridge is None:
        ridge, _ = pol._choose_ridge(rows)
    return pol._assemble(rows, ridge)


def _nw_variance(d: list[float], lags: int) -> float:
    n = len(d)
    mean = sum(d) / n
    e = [x - mean for x in d]
    var = sum(x * x for x in e) / n
    for lag in range(1, min(lags, n - 1) + 1):
        w = 1 - lag / (lags + 1)
        var += 2 * w * sum(e[i] * e[i - lag] for i in range(lag, n)) / n
    return max(var, 1e-12)


def dm_test(diffs: list[float], lags: int) -> dict[str, float]:
    """Diebold-Mariano with HLN correction; diffs are per-date (variant - reference), oriented so >0 is better."""
    from scipy.stats import t as student_t

    n = len(diffs)
    if n < 3:
        return {"n": n, "mean": float("nan"), "stat": float("nan"), "p_value": float("nan")}
    mean = sum(diffs) / n
    stat = mean / math.sqrt(_nw_variance(diffs, lags) / n)
    h = 1
    stat *= math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * (1 - student_t.cdf(abs(stat), df=n - 1))
    return {"n": n, "mean": round(mean, 4), "stat": round(stat, 3), "p_value": round(p, 4)}


def run(ledger_path: Path, ridge: float | None = None) -> dict[str, Any]:
    rows = pol._rows(list(csv.DictReader(ledger_path.open(newline="", encoding="utf-8"))))
    split_of = {r["ticker"]: r["split"] for r in rows}
    dates = sorted({r["as_of"] for r in rows})
    calendar = _calendar()

    folds = []
    for t in dates:
        known = known_dates(t, dates, calendar)
        test_rows = [r for r in rows if r["as_of"] == t and split_of[r["ticker"]] in ("val", "test")]
        if not known or not test_rows:
            continue
        fold: dict[str, Any] = {"test_date": t, "known_dates": known, "n_test": len(test_rows), "variants": {}}
        fold["variants"]["current"] = {"dates": [], "metrics": pol._metrics(pol._predictions(None, test_rows))}
        fitted: dict[tuple[str, ...], dict[str, Any]] = {}
        for name, days in WINDOWS.items():
            use = tuple(window(known, days))
            train = [r for r in rows if r["as_of"] in use and r["split"] == "train"]
            if len(train) < MIN_TRAIN_ROWS:
                continue
            if use not in fitted:
                fitted[use] = fit(train, ridge)
            policy = fitted[use]
            fold["variants"][name] = {
                "dates": list(use),
                "weights": policy["weights"],
                "metrics": pol._metrics(pol._predictions(policy, test_rows)),
            }
        folds.append(fold)
        print(t, {k: (len(v["dates"]), v["metrics"]["spearman"]) for k, v in fold["variants"].items()}, flush=True)

    variants = ["current", *WINDOWS]
    summary: dict[str, Any] = {}
    for v in variants:
        present = [f for f in folds if v in f["variants"]]
        if present:
            summary[v] = {"n_dates": len(present),
                          **{m: round(sum(f["variants"][v]["metrics"][m] for f in present) / len(present), 4)
                             for m in METRICS}}
    # Overlapping 60-trading-day outcome windows between test dates about two weeks apart.
    lags = max(1, round(HORIZON_DAYS / 10) - 1)
    tests: dict[str, Any] = {}
    for ref, other in [("current", v) for v in WINDOWS] + [("all", v) for v in WINDOWS if v != "all"]:
        common = [f for f in folds if ref in f["variants"] and other in f["variants"]]
        tests[f"{other}_vs_{ref}"] = {}
        for m in METRICS:
            sign = 1 if HIGHER_IS_BETTER[m] else -1
            diffs = [sign * (f["variants"][other]["metrics"][m] - f["variants"][ref]["metrics"][m]) for f in common]
            tests[f"{other}_vs_{ref}"][m] = dm_test(diffs, lags)
    return {"ledger": ledger_path.name, "windows_days": WINDOWS, "nw_lags": lags,
            "folds": folds, "summary": summary, "dm_tests": tests}


def render(result: dict[str, Any]) -> str:
    lines = [f"# Walk-forward evaluation ({result['ledger']})", "",
             "Each test date: learn from TRAIN companies on dates whose 60-day outcome was already known; "
             "score VAL + TEST companies on that date. Means over test dates.", "",
             "| Variant | Test dates | Spearman ρ | Rank MAE (pts) | Accuracy | Macro F1 |",
             "|---|---:|---:|---:|---:|---:|"]
    for v, s in result["summary"].items():
        lines.append(f"| {v} | {s['n_dates']} | {s['spearman']:.3f} | {s['rank_mae_pts']:.2f} | "
                     f"{s['accuracy']:.3f} | {s['macro_f1']:.3f} |")
    lines += ["", "Diebold-Mariano (HLN-corrected, Newey-West lags "
              f"{result['nw_lags']}): mean per-date gain (positive = better) and p-value.", "",
              "| Comparison | Spearman ρ | Rank MAE | Accuracy | Macro F1 |", "|---|---|---|---|---|"]
    for name, by_metric in result["dm_tests"].items():
        cells = [f"{by_metric[m]['mean']:+.3f} (p={by_metric[m]['p_value']:.3f})" for m in METRICS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## Per test date", "",
              "| Test date | Known learning dates | Current ρ | All ρ | Last 3m ρ | Last 2m ρ | Last 1m ρ |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for f in result["folds"]:
        get = lambda v: f"{f['variants'][v]['metrics']['spearman']:.3f}" if v in f["variants"] else "—"
        known = f"{f['known_dates'][0]} → {f['known_dates'][-1]} ({len(f['known_dates'])})"
        lines.append(f"| {f['test_date']} | {known} | " + " | ".join(get(v) for v in ["current", *WINDOWS]) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ledger", type=Path, default=LEARNING_DIR / "ledger_walkforward_mistral.csv")
    parser.add_argument("--ridge", type=float, help="fixed ridge (default: chosen by grouped CV in each fold)")
    parser.add_argument("--name", default=None, help="report name suffix")
    args = parser.parse_args()
    result = run(args.ledger, args.ridge)
    name = args.name or args.ledger.stem
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / f"walk_forward_{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (REPORT_DIR / f"walk_forward_{name}.md").write_text(render(result), encoding="utf-8")
    print(render(result))


if __name__ == "__main__":
    main()
