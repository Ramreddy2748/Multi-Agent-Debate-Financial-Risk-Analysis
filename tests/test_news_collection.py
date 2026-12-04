import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from data_preprocessing import collect_all_news as can
from data_preprocessing.collect_all_news import _coverage_report, _even_sample, _normalize_finnhub
from data_preprocessing.news_store import merge_news_rows


class NewsCollectionTests(unittest.TestCase):
    def test_finnhub_normalization(self):
        rows = _normalize_finnhub("AAPL", "Apple Inc.", [{"datetime": 1735689600, "headline": "Apple earnings", "summary": "Revenue rose", "source": "Wire", "url": "https://x/1"}])
        self.assertEqual(rows[0]["ticker"], "AAPL")
        self.assertEqual(rows[0]["title"], "Apple earnings")
        self.assertEqual(rows[0]["provider"], "finnhub")
        self.assertTrue(rows[0]["published_at"].endswith("+00:00"))

    def test_merge_preserves_existing_and_deduplicates_url(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "news.csv"
            merge_news_rows(path, [{"ticker": "AAPL", "company": "Apple", "published_at": "2026-01-01", "title": "Old", "url": "https://x/1"}])
            result = merge_news_rows(path, [
                {"ticker": "AAPL", "company": "Apple", "published_at": "2026-01-01", "title": "Replacement", "url": "https://x/1"},
                {"ticker": "MSFT", "company": "Microsoft", "published_at": "2026-01-02", "title": "New", "url": "https://x/2"},
            ])
            self.assertEqual(len(result), 2)
            self.assertEqual(set(result["ticker"]), {"AAPL", "MSFT"})
            self.assertEqual(result[result["ticker"] == "AAPL"]["title"].tolist(), ["Replacement"])

    def test_even_sample_spans_the_window(self):
        rows = [{"url": str(i), "published_at": f"2026-01-{i + 1:02d}", "title": str(i)} for i in range(10)]
        selected = _even_sample(rows, 4)
        self.assertEqual([row["title"] for row in selected], ["0", "3", "6", "9"])

    def test_coverage_report_counts_zero_tickers(self):
        universe = [{"ticker": "AAPL", "company": "Apple", "sector": "Tech"}, {"ticker": "MSFT", "company": "Microsoft", "sector": "Tech"}]
        frame = pd.DataFrame([{"ticker": "AAPL", "company": "Apple", "title": "Apple stock earnings", "description": "revenue", "source": "Finnhub", "url": "x", "published_at": "2026-01-01", "provider": "finnhub"}])
        report, markdown = _coverage_report(universe, frame)
        self.assertEqual(report["companies_with_at_least_1"], 1)
        self.assertEqual(report["zero_headline_tickers"], ["MSFT"])
        self.assertIn("MSFT", markdown)


def _response(status, payload=None):
    response = Mock()
    response.status_code = status
    response.json.return_value = payload if payload is not None else []
    return response


def _article(day, n, month=1):
    return {"datetime": int(pd.Timestamp(f"2026-{month:02d}-{day:02d} 12:00", tz="UTC").timestamp()) + n,
            "headline": f"Apple stock earnings {day}-{n}", "summary": "revenue", "source": "Wire",
            "url": f"https://x/{month}-{day}-{n}"}


class CollectorBehaviourTests(unittest.TestCase):
    def setUp(self):
        self.sleep = patch("data_preprocessing.collect_all_news.time.sleep").start()
        patch.object(can.FINNHUB_LIMITER, "wait").start()
        self.addCleanup(patch.stopall)

    def test_429_is_retried_with_backoff(self):
        session = Mock()
        session.get.side_effect = [_response(429), _response(200, [])]
        response = can._request_with_retry(session, "u", {})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(session.get.call_count, 2)
        self.assertGreaterEqual(self.sleep.call_args[0][0], 2)

    def test_auth_failure_disables_source(self):
        session = Mock()
        session.get.return_value = _response(401)
        with self.assertRaises(can.SourceDisabled):
            can._request_with_retry(session, "u", {})
        self.assertEqual(session.get.call_count, 1)

    def test_capped_month_is_split_and_sample_spans_month(self):
        session = Mock()
        capped = [_article(31, n) for n in range(250)]  # newest-only response for the whole month

        def get(url, params, timeout):
            start = date.fromisoformat(params["from"])
            if params["from"] == "2026-01-01" and params["to"] == "2026-01-31":
                return _response(200, capped)
            return _response(200, [_article(start.day, n) for n in range(20)])

        session.get.side_effect = get
        rows = can._finnhub_window(session, "AAPL", "Apple", date(2026, 1, 1), date(2026, 1, 31), "k", 50)
        self.assertEqual(session.get.call_count, 1 + can.SPLIT_CHUNKS)
        sample = can._even_sample(rows, 50)
        days = {row["published_at"][:10] for row in sample}
        self.assertEqual(len(sample), 50)
        self.assertGreaterEqual(len(days), can.SPLIT_CHUNKS)

    def test_split_days_covers_window_without_gaps(self):
        parts = can._split_days(date(2026, 2, 1), date(2026, 2, 28), 4)
        self.assertEqual(parts[0][0], date(2026, 2, 1))
        self.assertEqual(parts[-1][1], date(2026, 2, 28))
        for (_, end), (start, _) in zip(parts, parts[1:]):
            self.assertEqual(start, end + timedelta(days=1))


class CollectRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        universe = root / "universe.csv"
        pd.DataFrame([{"ticker": "AAPL", "company": "Apple Inc.", "sector": "Technology"},
                      {"ticker": "MSFT", "company": "Microsoft Corp", "sector": "Technology"}]).to_csv(universe, index=False)
        self.bronze = root / "news.csv"
        pd.DataFrame([{"ticker": "NVDA", "company": "Nvidia", "published_at": "2025-01-01", "title": "Nvidia stock earnings",
                       "url": "https://old/1"}]).to_csv(self.bronze, index=False)
        self.progress = root / "progress.json"
        for name, value in {"UNIVERSE_PATH": universe, "BRONZE_PATH": self.bronze, "PROGRESS_PATH": self.progress,
                            "REPORTS_PATH": root / "reports"}.items():
            patch.object(can, name, value).start()
        patch.object(can, "_month_windows", return_value=[(date(2026, 1, 1), date(2026, 1, 31), "2026-01"),
                                                          (date(2026, 2, 1), date(2026, 2, 28), "2026-02")]).start()
        self.addCleanup(patch.stopall)
        self.addCleanup(self.tmp.cleanup)

    def _finnhub(self, session, ticker, company, start, end, token, max_per_month):
        return [{"ticker": ticker, "company": company, "published_at": f"{start.isoformat()}T10:00:00+00:00",
                 "title": f"{company} stock earnings {start}", "description": "revenue", "source": "Wire",
                 "author": "", "url": f"https://shared/{start}", "provider": "finnhub"}]

    def test_run_appends_resumes_and_keeps_shared_urls(self):
        patch.object(can, "_load_api_key", return_value="k").start()
        fetch = patch.object(can, "_finnhub_window", side_effect=self._finnhub).start()
        can.collect(None, 2, ["finnhub"], 50, 1, True, False, False)
        frame = pd.read_csv(self.bronze)
        self.assertIn("NVDA", set(frame["ticker"]))                  # existing rows kept
        self.assertEqual(len(frame[frame["ticker"].isin(["AAPL", "MSFT"])]), 4)  # same URL kept per ticker
        self.assertEqual(fetch.call_count, 4)
        can.collect(None, 2, ["finnhub"], 50, 1, True, False, False)
        self.assertEqual(fetch.call_count, 4)                         # resume: nothing re-fetched

    def test_failed_month_is_not_marked_done(self):
        patch.object(can, "_load_api_key", return_value="k").start()
        calls = {"n": 0}

        def flaky(*args):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("HTTP 503 after retries")
            return self._finnhub(*args)

        patch.object(can, "_finnhub_window", side_effect=flaky).start()
        can.collect(["AAPL"], 2, ["finnhub"], 50, 1, True, False, False)
        completed = json.loads(self.progress.read_text())["completed"]
        self.assertIn("AAPL:2026-01:finnhub", completed)
        self.assertNotIn("AAPL:2026-02:finnhub", completed)

    def test_interrupt_keeps_finished_work_on_disk(self):
        patch.object(can, "_load_api_key", return_value="k").start()
        calls = {"n": 0}

        def interrupted(*args):
            calls["n"] += 1
            if calls["n"] == 3:
                raise KeyboardInterrupt
            return self._finnhub(*args)

        patch.object(can, "_finnhub_window", side_effect=interrupted).start()
        with self.assertRaises(KeyboardInterrupt):
            can.collect(None, 2, ["finnhub"], 50, 1, True, False, False)
        completed = json.loads(self.progress.read_text())["completed"]
        frame = pd.read_csv(self.bronze)
        # every month marked done has its rows on disk
        for key in completed:
            ticker, month, _ = key.split(":")
            self.assertTrue(((frame["ticker"] == ticker) & frame["published_at"].str.startswith(month)).any(), key)

    def test_missing_key_skips_finnhub_and_uses_fallback(self):
        patch.object(can, "_load_api_key", return_value=None).start()
        fetch = patch.object(can, "_finnhub_window").start()
        gdelt = Mock(return_value=[])
        patch.dict(can.FALLBACKS, {"gdelt": gdelt}).start()
        can.collect(["AAPL"], 2, ["finnhub", "gdelt"], 50, 1, True, False, False)
        fetch.assert_not_called()
        gdelt.assert_called_once()


class IngestDoesNotOverwriteTests(unittest.TestCase):
    def test_fetch_news_merges_into_existing_file(self):
        from data_preprocessing import ingest
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "newsapi_headlines_raw.csv"
            pd.DataFrame([{"ticker": "SO", "company": "Southern", "published_at": "2026-01-01", "title": "Old",
                           "url": "https://old/1"}]).to_csv(path, index=False)
            ticker = Mock()
            ticker.info = {"longName": "Apple Inc."}
            payload = {"articles": [{"publishedAt": "2026-02-01T00:00:00Z", "title": "New", "url": "https://new/1",
                                     "source": {"name": "Wire"}}]}
            with patch.object(ingest, "_load_api_key", return_value="k"), \
                 patch.object(ingest.yf, "Ticker", return_value=ticker), \
                 patch.object(ingest.SESSION, "get", return_value=_response(200, payload)), \
                 patch.object(ingest.config, "LOCAL_BRONZE", directory), \
                 patch.object(ingest.time, "sleep"):
                ingest.fetch_news(["AAPL"])
            self.assertEqual(set(pd.read_csv(path)["ticker"]), {"SO", "AAPL"})


if __name__ == "__main__":
    unittest.main()
