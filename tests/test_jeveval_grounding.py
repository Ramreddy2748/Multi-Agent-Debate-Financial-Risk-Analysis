import csv
import json
import tempfile
import unittest
from pathlib import Path

from agents.evaluation import jeveval_grounding as jg


def _report(market_claim="LORA_MODEL_INFERENCE", critic_type="llm_based_critic_with_local_fallback", calibrated=False):
    return {
        "ticker": "aapl",
        "agent_outputs": [
            {
                "agent": "Market + Volatility Agent",
                "risk_score": 6.4,
                "risk_label": "HIGH",
                "claim_type": market_claim,
                "metrics": {"annualized_volatility_pct": 42.15, "beta": 1.31, "calibration_applied": calibrated},
                "overall_assessment": "Volatility of 42.15% and beta of 1.31 point to HIGH market risk.",
                "rag_context": {"chunks": ["should be dropped"]},
            },
            {
                "agent": "Macro-Economic Agent",
                "risk_score": 5.1,
                "risk_label": "MODERATE",
                "claim_type": "DERIVED_ESTIMATE",
                "evidence": ["Fed funds rate is 4.33%."],
                "justification": "Rates remain restrictive.",
            },
        ],
        "final_output": {
            "critic_type": critic_type,
            "final_risk_score": 5.83,
            "final_risk_label": "MODERATE",
            "final_decision": "Final risk is MODERATE at 5.83/10.",
            "agent_scorecard": ["Market + Volatility Agent: HIGH (6.4/10)"],
        },
        "jeveval_inputs": {"macro_prompt": "Fed Funds Rate  : 4.33%"},
    }


class BuildCasesTests(unittest.TestCase):
    def test_builds_all_three_targets(self):
        cases, skipped = jg.build_cases([_report()])
        self.assertEqual(sorted(c["target"] for c in cases), ["critic", "macro", "market"])
        self.assertEqual(skipped, {"market": 0, "macro": 0, "critic": 0})

    def test_critic_input_is_what_the_critic_saw(self):
        critic = next(c for c in jg.build_cases([_report()])[0] if c["target"] == "critic")
        self.assertIn("should be dropped", critic["input"])  # RAG context was in the critic prompt
        self.assertIn("5.83", critic["input"])  # critic's own score is allowed evidence

    def test_market_rule_fallback_is_skipped_and_lora_text_is_a_control(self):
        self.assertIsNone(jg.market_case(_report(market_claim="MARKET_RULE_BASED")))
        self.assertEqual(jg.market_case(_report())["variant"], "template")

    def test_macro_v2_claim_is_a_template_control(self):
        report = _report()
        macro = report["agent_outputs"][1]
        macro.update({"claim_type": "MACRO_V2_LORA_FORECAST", "sector": "Energy",
                      "metrics": {"etf": "XLE", "expected_vol_pct": 18.0},
                      "evidence": ["Model forecasts next-60-trading-day annualized volatility at 18.00%."]})
        case = jg.macro_case(report)
        self.assertEqual((case["target"], case["variant"]), ("macro", "template"))
        self.assertIn("18.0", case["input"])

    def test_macro_without_saved_prompt_is_skipped(self):
        report = _report()
        report.pop("jeveval_inputs")
        self.assertIsNone(jg.macro_case(report))

    def test_critic_variant(self):
        self.assertEqual(jg.critic_case(_report())["variant"], "template")
        self.assertEqual(jg.critic_case(_report(critic_type="claude:claude-sonnet-5-5"))["variant"], "llm")


class PerturbTests(unittest.TestCase):
    def test_changes_a_grounded_number_to_one_not_in_input(self):
        case = jg.market_case(_report())
        changed = jg.perturb(case)
        self.assertTrue(changed["perturbed"])
        self.assertTrue(changed["case_id"].endswith(":perturbed"))
        self.assertNotEqual(changed["actual_output"], case["actual_output"])
        new_numbers = jg._numbers_in(changed["actual_output"]) - jg._numbers_in(case["actual_output"])
        self.assertTrue(new_numbers)
        self.assertFalse(new_numbers & jg._numbers_in(case["input"]))

    def test_prefers_decimal_values_over_context_integers(self):
        case = {"case_id": "X", "input": '{"horizon": 60, "vol": 11.0}', "actual_output": "Next 60 days volatility 11.0%."}
        self.assertTrue(jg.perturb(case)["perturbation"].startswith("11.0"))

    def test_returns_none_when_no_grounded_number(self):
        case = {"case_id": "X", "input": "beta 1.31", "actual_output": "Risk looks elevated."}
        self.assertIsNone(jg.perturb(case))


class NumberCheckTests(unittest.TestCase):
    def test_rounding_percent_scale_dates_and_model_names_are_accepted(self):
        inp = '{"vol": 0.42153, "score": 6.4, "date": "2026-09-30", "expected_vol_pct": 11.0}'
        out = "Phi-4-mini says volatility 42.2% and 11.00% expected; score 6.40 as of 2026-09-30."
        self.assertEqual(jg.unsupported_numbers(out, inp), [])

    def test_invented_number_and_date_are_flagged(self):
        inp = '{"score": 4.4, "date": "2026-09-30"}'
        out = "Weights 0.45 give 4.4, rounded up to 4.6; data dated 2025-09-27."
        self.assertEqual(jg.unsupported_numbers(out, inp), ["2025-09-27", "0.45", "4.6"])


class SummaryTests(unittest.TestCase):
    def test_negative_control_pairs(self):
        rows = [
            {"case_id": "A:critic:llm", "target": "critic", "variant": "llm", "perturbed": False, "score": 0.9},
            {"case_id": "A:critic:llm:perturbed", "target": "critic", "variant": "llm", "perturbed": True, "score": 0.3},
            {"case_id": "B:critic:llm", "target": "critic", "variant": "llm", "perturbed": False, "error": "boom"},
        ]
        summary = jg.summarize(rows)
        self.assertEqual(summary["negative_control"], {"pairs": 1, "mean_drop": 0.6, "share_scored_lower": 1.0})
        self.assertEqual(summary["by_group"]["critic/llm/original"]["n"], 1)
        self.assertEqual(summary["errors"], 1)

    def test_agreement_and_kappa(self):
        with tempfile.TemporaryDirectory() as tmp:
            labels, results = Path(tmp) / "l.csv", Path(tmp) / "r.csv"
            with labels.open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["case_id", "human_grounded"])
                w.writerows([["a", "1"], ["b", "0"], ["c", "1"], ["d", ""]])
            with results.open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["case_id", "score"])
                w.writerows([["a", "0.8"], ["b", "0.2"], ["c", "0.4"], ["d", "0.9"]])
            result = jg.agreement(labels, results)
        self.assertEqual(result["n"], 3)
        self.assertAlmostEqual(result["agreement"], 0.6667, places=3)
        self.assertEqual(result["disagreements"], ["c"])


class DryRunTests(unittest.TestCase):
    def test_dry_run_writes_cases_without_deepeval(self):
        with tempfile.TemporaryDirectory() as tmp:
            reports, out = Path(tmp) / "reports", Path(tmp) / "out"
            reports.mkdir()
            (reports / "AAPL.json").write_text(json.dumps(_report()))
            jg.main(["evaluate", "--reports-dir", str(reports), "--out-dir", str(out), "--dry-run"])
            lines = (out / "test_cases.jsonl").read_text().splitlines()
            self.assertGreaterEqual(len(lines), 3)
            self.assertTrue((out / "hand_labels.csv").exists())


if __name__ == "__main__":
    unittest.main()
