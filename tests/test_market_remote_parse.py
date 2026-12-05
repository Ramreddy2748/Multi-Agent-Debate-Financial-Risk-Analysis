"""Remote market model output parsing (no network)."""

import unittest

from agents.market.remote_client import extract_json


class RemoteParseTests(unittest.TestCase):
    def test_complete_json(self):
        self.assertEqual(extract_json('{"market_risk_score": 6.9, "market_risk_label": "HIGH"}'),
                         {"market_risk_score": 6.9, "market_risk_label": "HIGH"})

    def test_truncated_json_keeps_answer_fields(self):
        text = ' {"market_risk_score":5.87,"market_risk_label":"MODERATE","forward_vol_risk_point_score":5.87,"forward_vol'
        self.assertEqual(extract_json(text), {"market_risk_score": 5.87, "market_risk_label": "MODERATE"})

    def test_unclosed_answer_with_nested_object_keeps_answer_fields(self):
        text = (' {"market_risk_score":5.6,"market_risk_label":"MODERATE","forward_vol_risk_point_in_time":'
                '{"ticker":"ACN","features":{"latest_close":281.9,"beta":0.9},"evidence":["Beta')
        self.assertEqual(extract_json(text), {"market_risk_score": 5.6, "market_risk_label": "MODERATE"})

    def test_garbage_is_none(self):
        self.assertIsNone(extract_json('{"market_risk_score": 5'))


if __name__ == "__main__":
    unittest.main()
