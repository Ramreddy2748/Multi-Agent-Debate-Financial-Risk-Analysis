"""The LOW/MODERATE/HIGH rule must be exactly Fama-French 30/40/30 on percentiles."""

import json
from pathlib import Path

import pytest

from agents.market import labels

ROOT = Path(__file__).resolve().parents[1]


def test_breakpoints_are_30_and_70():
    assert labels.label_from_percentile(0.30) == "LOW"
    assert labels.label_from_percentile(0.3001) == "MODERATE"
    assert labels.label_from_percentile(0.70) == "MODERATE"
    assert labels.label_from_percentile(0.7001) == "HIGH"


def test_score_is_linear_and_consistent_with_labels():
    for pct in (0.0, 0.1, 0.3, 0.5, 0.7, 0.95, 1.0):
        score = labels.score_from_percentile(pct)
        assert score == pytest.approx(1 + 9 * pct, abs=0.01)
        assert labels.label_from_score(score) == labels.label_from_percentile(pct)


def test_v1_inverse_is_exact_and_monotone():
    def v1(p):  # legacy forward map
        return 1 + p * 7.5 if p <= 1 / 3 else 3.5 + (p - 1 / 3) * 7.5 if p <= 2 / 3 else 6 + (p - 2 / 3) * 12
    grid = [i / 100 for i in range(101)]
    assert all(abs(labels.v1_percentile_from_score(v1(p)) - p) < 1e-9 for p in grid)
    scores = [1 + i * 0.09 for i in range(101)]
    pcts = [labels.v1_percentile_from_score(s) for s in scores]
    assert pcts == sorted(pcts)


def test_training_labels_are_30_40_30():
    path = ROOT / "data" / "eval" / "market_forward" / "train.jsonl"
    if not path.exists():
        pytest.skip("dataset not built")
    counts = {"LOW": 0, "MODERATE": 0, "HIGH": 0}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        assert row["meta"]["label_scheme"] == labels.SCHEME
        label = json.loads(row["messages"][2]["content"])["market_risk_label"]
        assert label == labels.label_from_percentile(row["meta"]["percentile"])
        counts[label] += 1
    total = sum(counts.values())
    assert abs(counts["LOW"] / total - 0.30) < 0.02
    assert abs(counts["MODERATE"] / total - 0.40) < 0.02
    assert abs(counts["HIGH"] / total - 0.30) < 0.02
