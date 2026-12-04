"""Guards for the canonical evaluation holdout (agents/evaluation/holdout.py)."""

import json
from pathlib import Path

import pytest

from agents.evaluation import holdout

ROOT = Path(__file__).resolve().parents[1]


def _chat(ticker: str, extra: dict | None = None) -> list[dict]:
    features = {"annualized_volatility": 0.2, **(extra or {})}
    return [
        {"role": "system", "content": "s"},
        {"role": "user", "content": json.dumps({"ticker": ticker, "features": features})},
        {"role": "assistant", "content": json.dumps({"market_risk_label": "LOW"})},
    ]


def test_split_is_deterministic_and_disjoint():
    first = holdout.build_split()
    second = holdout.build_split()
    assert first == second
    tickers = [row["ticker"] for row in first]
    assert len(tickers) == len(set(tickers))
    assert {row["split"] for row in first} == set(holdout.SPLITS)


def test_every_sector_reaches_test_split():
    rows = holdout.build_split()
    sectors = {row["sector"] for row in rows if row["sector"] != "Unknown"}
    test_sectors = {row["sector"] for row in rows if row["split"] == "test"}
    assert sectors <= test_sectors


def test_persisted_split_matches_rebuild():
    if not holdout.SPLIT_PATH.exists():
        pytest.skip("holdout split not built")
    rebuilt = {row["ticker"]: row["split"] for row in holdout.build_split()}
    assert holdout.load_split() == rebuilt, "Gold changed: the persisted split no longer matches a rebuild"


def test_sanitize_strips_gold_fields():
    example, removed = holdout.sanitize_example({"messages": _chat("AAPL", {"gold_volatility_risk": 2.3})})
    assert removed == 1
    assert "gold_" not in example["messages"][1]["content"]


def test_guard_blocks_test_tickers():
    if not holdout.SPLIT_PATH.exists():
        pytest.skip("holdout split not built")
    test_ticker = next(iter(holdout.tickers_for("test")))
    train_ticker = next(iter(holdout.tickers_for("train")))
    holdout.guard_training_rows([_chat(train_ticker)])
    with pytest.raises(SystemExit):
        holdout.guard_training_rows([_chat(train_ticker), _chat(test_ticker)])


@pytest.mark.parametrize("name", ["train", "val", "test"])
def test_exported_market_split_is_clean(name):
    path = ROOT / "data" / "eval" / "market" / f"{name}.jsonl"
    if not path.exists():
        pytest.skip("market split not exported")
    allowed = holdout.tickers_for(name)
    for line in path.read_text(encoding="utf-8").splitlines():
        user = json.loads(json.loads(line)["messages"][1]["content"])
        assert user["ticker"] in allowed
        assert not any(key.startswith("gold_") for key in user["features"])
