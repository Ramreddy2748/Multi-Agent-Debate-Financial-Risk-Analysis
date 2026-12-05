"""Current critic rule: Bates-Granger weights + Fama-French 30/40/30 labels."""

from agents.market import labels
from agents.orchestrator import critic_agent as c
from agents.orchestrator import critic_rule


def test_weights_are_fitted_and_sum_to_one():
    cfg = critic_rule.config()
    assert cfg["method"] == "bates_granger_inverse_mse"
    w = cfg["weights"]
    assert abs(sum(w.values()) - 1.0) < 1e-6
    # Bates-Granger: the agent with the smallest training error gets the largest weight.
    mse = cfg["mse_vs_realized_percentile"]
    assert max(w, key=w.get) == min(mse, key=mse.get)


def test_score_is_percentile_and_label_is_30_40_30():
    ref = critic_rule.config()["reference"]
    for avg in (ref[0], ref[len(ref) // 2], ref[-1]):
        score, label, pct = critic_rule.score_and_label(avg)
        assert score == round(1 + 9 * pct, 2)
        assert label == labels.label_from_percentile(pct)
        assert label == labels.label_from_score(score)


def test_llm_score_is_anchored_to_rule_and_relabelled():
    rule = {"final_risk_score": 5.0, "final_risk_label": "MODERATE", "weighted_average": 5.1}
    out = c._anchor_llm_score({"final_risk_score": 9.0, "final_risk_label": "HIGH"}, dict(rule))
    assert out["final_risk_score"] == 6.0
    assert out["final_risk_label"] == "MODERATE"
    assert out["llm_score_before_anchor"] == 9.0


def test_prompt_states_the_rule():
    outputs = [{"agent": n, "risk_score": 5.0, "risk_label": "MODERATE"} for n in critic_rule.AGENT_NAMES.values()]
    rules = c._critic_prompt(outputs, "q")["scoring_rules"]
    assert rules["agent_weights"] == critic_rule.weights_by_name()
    assert "30/40/30" in rules["label_thresholds"]


def test_agent_labels_follow_30_40_30_and_keep_model_label():
    ref = critic_rule.config()["agent_reference"]["sentiment"]["scores"]
    high = {"agent": "Sentiment Agent", "risk_score": ref[-1], "risk_label": "MODERATE",
            "claim_type": "FINBERT_SENTIMENT_INFERENCE", "overall_assessment": "News sentiment risk is MODERATE."}
    out = critic_rule.relabel_agent_output(dict(high))
    assert out["risk_label"] == "HIGH"
    assert out["model_label"] == "MODERATE"
    assert out["overall_assessment"] == "News sentiment risk is HIGH."
    low = critic_rule.relabel_agent_output({**high, "risk_score": ref[0]})
    assert low["risk_label"] == "LOW"


def test_relabel_updates_evidence_that_quotes_the_old_label():
    ref = critic_rule.config()["agent_reference"]["macro"]["scores"]
    macro = {"agent": "Macro-Economic Agent", "risk_score": ref[-1], "risk_label": "MODERATE",
             "claim_type": "MACRO_V2_LORA_FORECAST",
             "evidence": ["Forecast as-of date is 2026-11-30.",
                          f"Model predicted macro risk label MODERATE with score {ref[-1]:.2f}/10."]}
    out = critic_rule.relabel_agent_output(macro)
    assert out["risk_label"] == "HIGH"
    assert out["evidence"][0] == "Forecast as-of date is 2026-11-30."
    assert out["evidence"][1].startswith("Model predicted macro risk label HIGH (rank among training companies")
    assert "the model's own label was MODERATE" in out["evidence"][1]


def test_news_mojibake_is_repaired():
    from agents.sentiment.finbert import fix_mojibake

    assert fix_mojibake("Appaloosa\xe2\x80\x99s Q3 \xe2\x80\x94 Brand\xc2\xae") == "Appaloosa’s Q3 — Brand®"
    assert fix_mojibake("Nestlé, Café") == "Nestlé, Café"  # correct text is left alone


def test_fallbacks_and_market_are_not_relabelled():
    fallback = {"agent": "Sentiment Agent", "risk_score": 9.0, "risk_label": "HIGH", "claim_type": "VADER_BASELINE_FALLBACK"}
    assert critic_rule.relabel_agent_output(dict(fallback))["risk_label"] == "HIGH"
    market = {"agent": "Market + Volatility Agent", "risk_score": 9.0, "risk_label": "HIGH", "claim_type": "LORA_MODEL_INFERENCE"}
    assert "model_label" not in critic_rule.relabel_agent_output(dict(market))
    abstain = {"agent": "Sentiment Agent", "risk_score": None, "risk_label": "UNAVAILABLE", "claim_type": "FINBERT_SENTIMENT_INFERENCE"}
    assert critic_rule.relabel_agent_output(dict(abstain))["risk_label"] == "UNAVAILABLE"


def test_headline_naming_the_company_is_scored_before_its_description():
    from agents.sentiment.finbert import _headline_candidates

    meta = {"title": "Prediction: Meta Could Be One of the Biggest AI Winners Over the Next 5 Years",
            "description": "Meta shed 17% in a month after a nine-figure legal charge. Yet a new AI product is drawing users."}
    cands = _headline_candidates(meta, "META", "Meta Platforms")
    assert cands[0] == ("Prediction: Meta Could Be One of the Biggest AI Winners Over the Next 5 Years.", "headline")
    assert cands[1][0] == "Meta shed 17% in a month after a nine-figure legal charge."  # used only if the headline is neutral
    # A headline that does not name the company keeps the sentences about it.
    apple = {"title": "Tracking Appaloosa's Portfolio - Q3 2026", "description": "Micron grew. Apple was exited."}
    assert _headline_candidates(apple, "AAPL", "Apple") == [("Apple was exited.", True)]
