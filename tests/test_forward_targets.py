"""No-look-ahead guarantees for agents/evaluation/build_forward_targets.py."""

import json
from pathlib import Path

import pytest

from agents.evaluation import build_forward_targets as fwd
from agents.market.rule_based import MarketAgent

ROOT = Path(__file__).resolve().parents[1]


def _series(n: int = 200) -> list[dict[str, str]]:
    rows, close = [], 100.0
    for i in range(n):
        ret = 0.01 if i % 2 else -0.008
        close *= 1 + ret
        rows.append({
            "date": f"2026-{1 + i // 28:02d}-{1 + i % 28:02d}",
            "close": str(close),
            "daily_return": str(ret),
            "rolling_vol_30d": "0.2",
            "rolling_vol_60d": "0.2",
            "sma_50": str(close),
            "beta": "9.99",       # end-of-period snapshot values that must be ignored
            "52w_high": "99999",
        })
    return rows


def test_features_ignore_future_rows():
    rows = _series()
    as_of = rows[120]["date"]
    mkt = {row["date"]: float(row["daily_return"]) for row in rows}
    shocked = [dict(row) for row in rows]
    for row in shocked[121:]:
        row["close"] = str(float(row["close"]) * 10)
        row["daily_return"] = "0.5"
    agent = MarketAgent()
    base = agent._market_score(fwd.point_in_time_rows(rows, as_of, 60, mkt))[1]
    after = agent._market_score(fwd.point_in_time_rows(shocked, as_of, 60, mkt))[1]
    assert base == after


def test_snapshot_columns_are_recomputed():
    rows = _series()
    mkt = {row["date"]: float(row["daily_return"]) for row in rows}
    window = fwd.point_in_time_rows(rows, rows[120]["date"], 60, mkt)
    assert float(window[-1]["beta"]) != 9.99
    assert float(window[-1]["52w_high"]) == max(float(r["close"]) for r in rows[:121])


def test_forward_vol_uses_only_future():
    rows = _series()
    as_of = rows[100]["date"]
    changed = [dict(row) for row in rows]
    for row in changed[:101]:
        row["daily_return"] = "0.3"
    assert fwd.forward_vol(rows, as_of, 60) == fwd.forward_vol(changed, as_of, 60)
    assert fwd.forward_vol(rows, rows[-10]["date"], 60) is None


def test_percentile_score_matches_label_thresholds():
    ref = sorted(float(i) for i in range(300))
    assert fwd._label(fwd._percentile_score(10.0, ref)) == "LOW"
    assert fwd._label(fwd._percentile_score(150.0, ref)) == "MODERATE"
    assert fwd._label(fwd._percentile_score(290.0, ref)) == "HIGH"


def test_built_dataset_respects_ticker_and_time_split():
    manifest_path = ROOT / "data" / "eval" / "market_forward" / "manifest.json"
    if not manifest_path.exists():
        pytest.skip("forward dataset not built")
    manifest = json.loads(manifest_path.read_text())
    from agents.evaluation.holdout import tickers_for
    test_date = next(d for d, m in manifest["as_of_dates"].items() if m["period"] == "test_period")
    train_windows_end = max(m["forward_window"][1] for m in manifest["as_of_dates"].values() if m["period"] == "train_period")
    assert train_windows_end <= test_date
    for name in ("train", "val", "test"):
        allowed = tickers_for(name)
        for line in (manifest_path.parent / f"{name}.jsonl").read_text().splitlines():
            user = json.loads(json.loads(line)["messages"][1]["content"])
            assert user["ticker"] in allowed
            assert (user["as_of_date"] == test_date) == (name == "test")
