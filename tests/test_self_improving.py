"""Self-improving critic: learns weights from outcomes, gates, and needs human approval."""

import csv
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents.learning import ledger as led
from agents.learning import policy as pol


def _synthetic_ledger(path: Path, n_tickers: int = 300, informative: bool = True) -> None:
    rng = random.Random(0)
    splits = ["train"] * 7 + ["val"] * 2 + ["test"]
    rows = []
    for as_of in ("2026-01-15", "2026-02-13", led.TEST_DATE):
        latent = {f"T{i}": rng.random() for i in range(n_tickers)}
        ranked = led._rank_pct(latent)
        for i, (ticker, target) in enumerate(ranked.items()):
            signal = target if informative else rng.random()
            row = {f: "" for f in led.FIELDS}
            row.update({
                "ticker": ticker, "split": splits[i % len(splits)], "as_of": as_of, "price_date": as_of,
                "purpose": "report" if as_of == led.TEST_DATE else "learn",
                "market_score": round(1 + 9 * min(max(signal + rng.gauss(0, 0.15), 0), 1), 3),
                "fundamental_score": round(rng.uniform(1, 10), 3),                 # pure noise
                "sentiment_score": "" if i % 5 == 0 else round(rng.uniform(3, 7), 3),  # noise, sometimes missing
                "macro_score": round(1 + 9 * min(max(0.5 * signal + 0.5 * rng.random(), 0), 1), 3),
                "target_pct": round(target, 6),
                "target_label": "LOW" if target <= 0.3 else "MODERATE" if target <= 0.7 else "HIGH",
            })
            rows.append(row)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=led.FIELDS)
        writer.writeheader()
        writer.writerows(rows)


class SelfImprovingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.ledger = root / "ledger.csv"
        for name, value in {"POLICY_DIR": root, "CANDIDATE_PATH": root / "candidate.json", "ACTIVE_PATH": root / "active.json",
                            "HISTORY_DIR": root / "history", "REPORT_PATH": root / "report.md"}.items():
            patch.object(pol, name, value).start()
        patch.object(pol, "BOOTSTRAP", 200).start()
        self.addCleanup(patch.stopall)
        self.addCleanup(self.tmp.cleanup)

    def test_learns_to_trust_the_informative_agent_and_passes_gate(self):
        _synthetic_ledger(self.ledger)
        policy = pol.learn(self.ledger)
        w = policy["weights"]
        self.assertAlmostEqual(sum(w.values()), 1.0, places=3)
        self.assertGreater(w["market"], w["fundamental"])
        self.assertGreater(w["market"], pol.BASELINE_WEIGHTS["market"])
        self.assertTrue(policy["gate"]["passed"], policy["gate"])
        self.assertGreater(policy["validation"]["learned"]["spearman"], policy["validation"]["baseline"]["spearman"])
        self.assertTrue(pol.REPORT_PATH.exists())
        self.assertEqual(policy["status"], "candidate")
        self.assertNotIn(led.TEST_DATE, policy["learn_dates"])

    def test_no_signal_fails_gate_and_cannot_be_promoted(self):
        _synthetic_ledger(self.ledger, informative=False)
        policy = pol.learn(self.ledger)
        self.assertFalse(policy["gate"]["passed"])
        with self.assertRaises(SystemExit):
            pol.promote()

    def test_promote_and_rollback_are_versioned(self):
        _synthetic_ledger(self.ledger)
        pol.learn(self.ledger)
        active = pol.promote()
        self.assertEqual(active["status"], "active")
        self.assertTrue((pol.HISTORY_DIR / f"{active['version']}.json").exists())
        self.assertEqual(pol.load("best")["version"], active["version"])
        pol.rollback()
        self.assertIsNone(pol.load("active"))

    def test_apply_to_live_outputs_renormalizes_missing_agents(self):
        _synthetic_ledger(self.ledger)
        policy = pol.learn(self.ledger)
        outputs = [
            {"agent": "Fundamental Agent", "risk_score": 5.1},
            {"agent": "Market + Volatility Agent", "risk_score": 9.2, "claim_type": "MARKET_VOLATILITY_PERCENTILE"},
            {"agent": "Sentiment Agent", "risk_score": None, "risk_label": "UNAVAILABLE"},
            {"agent": "Macro-Economic Agent", "macro_risk_score": 7.0},
        ]
        result = pol.apply_to_outputs(policy, outputs)
        self.assertIn(result["final_risk_label"], {"HIGH", "MODERATE"})
        self.assertTrue(1.0 <= result["final_risk_score"] <= 10.0)
        sentiment = next(c for c in result["contributions"] if c["agent"] == "Sentiment Agent")
        self.assertEqual(sentiment["effective_weight"], 0.0)
        self.assertAlmostEqual(sum(c["effective_weight"] for c in result["contributions"]), 1.0, places=3)
        low = pol.apply_to_outputs(policy, [{**o, "risk_score": 1.5} if "Market" in o["agent"] else o for o in outputs])
        self.assertLess(low["final_risk_score"], result["final_risk_score"])

    def test_review_rule_flags_the_less_accurate_cases(self):
        _synthetic_ledger(self.ledger)
        policy = pol.learn(self.ledger)
        review = policy["review"]
        self.assertEqual(sum(review["flagged"]), pol.REVIEW_FLAG_BINS)
        flagged_rates = [r for r, f in zip(review["hit_rate"], review["flagged"]) if f]
        other_rates = [r for r, f in zip(review["hit_rate"], review["flagged"]) if not f]
        self.assertLessEqual(max(flagged_rates), min(other_rates))
        stats = policy["validation"]["review"]
        self.assertLess(stats["flagged_label_accuracy"], stats["unflagged_label_accuracy"])

    def test_review_when_dominant_agent_is_missing(self):
        _synthetic_ledger(self.ledger)
        policy = pol.learn(self.ledger)
        top = max(policy["weights"], key=policy["weights"].get)
        scores = {"fundamental": 5.0, "market": 5.0, "sentiment": 5.0, "macro": 5.0, top: None}
        if policy["weights"][top] > 1 - pol.MIN_WEIGHT_PRESENT:
            pred = pol.predict(policy, scores)
            self.assertTrue(pred["requires_human_review"])
            self.assertTrue(any("learned weight" in r for r in pred["review_reasons"]))

    def test_overview_tallies_every_test_company(self):
        _synthetic_ledger(self.ledger)
        policy = pol.learn(self.ledger)
        view = pol.overview(policy, self.ledger)
        self.assertEqual(view["n"], len(view["companies"]))
        self.assertEqual(sum(view["tally"].values()), view["n"])
        self.assertTrue(all(c["as_of"] == led.TEST_DATE for c in view["companies"]))
        self.assertAlmostEqual(view["learned_accuracy"], policy["test_report"]["learned"]["accuracy"], places=3)

    def test_calibration_is_monotone(self):
        _synthetic_ledger(self.ledger)
        policy = pol.learn(self.ledger)
        ys = [pol.calibrated(policy, "market", s) for s in (1, 3, 5, 7, 9, 10)]
        self.assertEqual(ys, sorted(ys))


class LedgerOutcomeTests(unittest.TestCase):
    def test_forward_outcome_drawdown_and_horizon(self):
        closes = [100, 110, 88, 99, 120, 121, 119, 122, 123, 121, 124, 125, 126]
        rows = [{"date": f"2026-01-{d + 1:02d}", "close": str(c),
                 "daily_return": str(0 if d == 0 else c / closes[d - 1] - 1)} for d, c in enumerate(closes)]
        out = led.forward_outcome(rows, "2026-01-01", horizon=12)
        self.assertAlmostEqual(out["fwd_dd"], 0.2)          # 110 -> 88
        self.assertGreater(out["fwd_vol"], 0)
        self.assertIsNone(led.forward_outcome(rows, "2026-01-02", horizon=12))  # not enough future

    def test_rank_pct_handles_ties(self):
        ranks = led._rank_pct({"a": 1.0, "b": 1.0, "c": 3.0})
        self.assertEqual(ranks["a"], ranks["b"])
        self.assertGreater(ranks["c"], ranks["a"])


class MarketPolicyInputTests(unittest.TestCase):
    """The policy must read the market signal it was learned on, not the LoRA score."""

    def test_lora_output_uses_baseline_percentile(self):
        lora = {"agent": "Market + Volatility Agent", "risk_score": 3.93, "claim_type": "LORA_MODEL_INFERENCE",
                "metrics": {"baseline_percentile": 0.1437, "model_percentile": 0.5067}}
        score, source = pol.market_policy_score(lora)
        self.assertEqual(source, "volatility_percentile")
        self.assertAlmostEqual(score, 1 + 9 * 0.1437, places=2)
        self.assertAlmostEqual(pol.scores_from_outputs([lora])["market"], score)

    def test_rule_output_is_used_as_is(self):
        rule = {"agent": "Market + Volatility Agent", "risk_score": 2.29, "claim_type": "MARKET_VOLATILITY_PERCENTILE"}
        self.assertEqual(pol.market_policy_score(rule), (2.29, "volatility_percentile"))

    def test_mistral_policy_reads_card_score(self):
        lora = {"agent": "Market + Volatility Agent", "risk_score": 3.93, "claim_type": "LORA_MODEL_INFERENCE",
                "metrics": {"baseline_percentile": 0.1437}}
        self.assertEqual(pol.market_policy_score(lora, "mistral_card"), (3.93, "mistral_card"))
        rule = {"agent": "Market + Volatility Agent", "risk_score": 2.29, "claim_type": "MARKET_VOLATILITY_PERCENTILE"}
        self.assertEqual(pol.market_policy_score(rule, "mistral_card"), (2.29, "volatility_percentile_fallback"))
        self.assertEqual(pol.market_input_of({"market_input": "mistral_card"}), "mistral_card")
        self.assertEqual(pol.market_input_of({}), "volatility_percentile")

    def test_no_percentile_leaves_market_out(self):
        legacy = {"agent": "Market + Volatility Agent", "risk_score": 6.4, "claim_type": "MARKET_RULE_BASED", "metrics": {}}
        self.assertEqual(pol.market_policy_score(legacy), (None, "unavailable"))
        self.assertIsNone(pol.scores_from_outputs([legacy])["market"])


if __name__ == "__main__":
    unittest.main()
