"""An agent that abstains (no score, label UNAVAILABLE) must be excluded, never replaced by a neutral 5.0."""

from agents.orchestrator import critic_agent as c

ABSTAIN = {
    "agent": "Sentiment Agent",
    "risk_score": None,
    "risk_label": "UNAVAILABLE",
    "confidence": 0.0,
    "claim_type": "NO_NEWS_EVIDENCE",
    "evidence": ["No NewsAPI headlines found."],
    "overall_assessment": "Sentiment risk is unavailable and was excluded from the final score.",
}


def test_abstention_is_valid_output():
    assert c._valid_agent_output(ABSTAIN)
    assert not c._valid_agent_output({**ABSTAIN, "risk_label": "MODERATE"})  # missing score is still invalid


def test_abstention_is_not_replaced_by_fallback():
    for mode in ("baseline", "self_healing"):
        out = c._run_one_specialist("Sentiment Agent", lambda: dict(ABSTAIN), mode, 0.5)
        assert out["claim_type"] == "NO_NEWS_EVIDENCE"
        assert out["risk_score"] is None
        assert out["excluded_from_verdict"] is True


def test_abstention_is_excluded_from_weighted_verdict():
    outputs = [
        {"agent": "Fundamental Agent", "risk_score": 5.11, "risk_label": "MODERATE", "confidence": 0.7},
        {"agent": "Market + Volatility Agent", "risk_score": 7.54, "risk_label": "HIGH", "confidence": 0.8},
        dict(ABSTAIN),
        {"agent": "Macro-Economic Agent", "risk_score": 6.4, "risk_label": "MODERATE", "confidence": 0.7},
    ]
    final = c._weighted_critic(outputs)
    assert final["excluded_agents"] == ["Sentiment Agent"]
    # Weighted average over the three agents that scored, weights renormalized.
    from agents.orchestrator import critic_rule

    w = critic_rule.weights()
    expected = (5.11 * w["fundamental"] + 7.54 * w["market"] + 6.4 * w["macro"]) / (
        w["fundamental"] + w["market"] + w["macro"])
    assert abs(final["weighted_average"] - expected) < 1e-3
    score, label, _ = critic_rule.score_and_label(expected)
    assert (final["final_risk_score"], final["final_risk_label"]) == (score, label)
