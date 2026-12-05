from agents.fundamental import finbert as fb

MDLZ = {
    "ticker": "MDLZ", "company": "Mondelez International, Inc.", "end_date": "2019-12-31", "filed": "2020-02-07",
    "cash_usd_m": "", "long_term_debt": "15875000000.0", "net_income_usd_m": "726.0",
    "operating_income_usd_m": "3843.0", "revenue": "6913000000.0", "revenue_alt": "27275.0",
    "stockholders_equity_usd_m": "27275.0", "total_assets_usd_m": "64549.0", "total_liabilities_usd_m": "37198.0",
}


def test_raw_dollar_fields_become_millions():
    n = fb.normalize_sec_row(MDLZ)
    assert n["long_term_debt"] == 15875.0
    assert n["revenue_m"] == 6913.0
    assert n["total_assets_usd_m"] == 64549.0  # already millions: unchanged
    assert n["cash_usd_m"] is None


def test_v2_text_uses_ratios_and_filing_age():
    text = fb.create_fundamental_text_v2(MDLZ, "2026-04-09")
    assert "6.3 years before the assessment date" in text
    assert "Long-term debt is 25% of assets" in text
    assert "Cash is unknown of assets" in text
    assert "15875000000" not in text  # no raw-dollar magnitudes reach the model


def test_score_from_probabilities_is_expected_percentile():
    assert fb.score_from_probabilities({"LOW": 1.0, "MODERATE": 0.0, "HIGH": 0.0}) == 2.35
    assert fb.score_from_probabilities({"LOW": 0.0, "MODERATE": 0.0, "HIGH": 1.0}) == 8.65
    assert fb.score_from_probabilities({"LOW": 0.3, "MODERATE": 0.4, "HIGH": 0.3}) == 5.5


def test_signals_use_normalized_revenue():
    positive, negative = fb.financial_signals(MDLZ)
    # net margin 726 / 6913 = 10.5%: profitable (raw-dollar revenue made it ~0% before)
    assert "Profit margin indicates positive earnings strength." in positive


def test_fundamental_freshness_allows_one_annual_cycle():
    from datetime import date, timedelta

    from agents.orchestrator.critic_agent import _freshness_review_reasons

    def iso(days):
        return (date.today() - timedelta(days=days)).isoformat()

    outputs = [
        {"agent": "Fundamental Agent", "as_of_date": iso(433)},  # last annual report, still current
        {"agent": "Market + Volatility Agent", "as_of_date": iso(1)},
    ]
    assert _freshness_review_reasons(outputs) == []
    outputs[0]["as_of_date"] = iso(2530)  # a missed filing (Mondelez case)
    assert any("Fundamental Agent evidence is 2530 days old (limit 456)" in w for w in _freshness_review_reasons(outputs))
    outputs[1]["as_of_date"] = iso(120)  # other agents keep the 90-day limit
    assert any("Market + Volatility Agent evidence is 120 days old (limit 90)" in w for w in _freshness_review_reasons(outputs))
