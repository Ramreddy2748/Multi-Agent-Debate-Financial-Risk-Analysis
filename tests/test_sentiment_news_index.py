"""Cached news index and as_of filtering for the Sentiment Agent (no FinBERT needed)."""

import csv
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents.sentiment import finbert as f

FIELDS = ["ticker", "company", "published_at", "title", "description", "source", "author", "url"]


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _row(ticker, day, title, url):
    return {"ticker": ticker, "company": "Acme Widgets Inc", "published_at": f"2026-{day}T12:00:00Z",
            "title": title, "description": "", "source": "Wire", "author": "", "url": url}


class SentimentNewsIndexTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.bronze = self.dir / "newsapi_headlines_raw.csv"
        _write(self.bronze, [
            _row("ACME", "01-10", "Acme Widgets stock rises on earnings", "u1"),
            _row("ACME", "03-15", "Acme Widgets shares fall after guidance cut", "u2"),
            _row("ACME", "06-20", "Acme Widgets revenue beats forecast", "u3"),
            _row("OTHR", "02-01", "Supplier says Acme Widgets earnings drove orders", "u4"),  # company-name match
            _row("OTHR", "02-02", "Acmes unrelated stock news", "u5"),                       # not a whole-word match
        ])
        patches = [patch.object(f, "BRONZE_DIR", self.dir), patch.object(f, "SILVER_DIR", self.dir),
                   patch.object(f, "_company_name_for_ticker", return_value="Acme Widgets Inc")]
        for p in patches:
            p.start()
        self.addCleanup(patch.stopall)
        self.addCleanup(self.tmp.cleanup)
        f._FILE_CACHE.clear()

    def urls(self, **kwargs):
        return [row["url"] for row in f._load_raw_news("ACME", **kwargs)]

    def test_newest_first_with_company_name_matches(self):
        self.assertEqual(self.urls(), ["u3", "u2", "u4", "u1"])

    def test_as_of_excludes_future_headlines(self):
        self.assertEqual(self.urls(as_of="2026-03-15"), ["u2", "u4", "u1"])  # whole day included
        self.assertEqual(self.urls(as_of="2026-01-09"), [])

    def test_index_reloads_when_file_changes(self):
        self.assertEqual(len(self.urls()), 4)
        rows = list(csv.DictReader(self.bronze.open()))
        _write(self.bronze, rows + [_row("ACME", "07-01", "Acme Widgets stock upgrade", "u6")])
        os.utime(self.bronze, (1, 2_000_000_000))  # make sure mtime differs
        self.assertEqual(self.urls()[0], "u6")

    def test_whole_token_positions(self):
        blob = "acme acmes xacme acme-1 acme"
        self.assertEqual(list(f._whole_token_positions(blob, "acme")), [0, 17, 24])

    def test_agent_abstains_before_any_news(self):
        with patch.object(f, "_score_headlines_with_finbert", side_effect=AssertionError("should not score")):
            result = f.run_sentiment_agent("ACME", as_of="2025-12-31")
        self.assertEqual(result["claim_type"], "NO_NEWS_EVIDENCE")
        self.assertIsNone(result["risk_score"])


if __name__ == "__main__":
    unittest.main()
