# Task: collect news headlines for all 519 companies

## Goal

The Sentiment Agent (`agents/sentiment/finbert.py`) can only score a company that has headlines. Today **518 of 519 companies have none**, so sentiment is excluded from almost every verdict. Build a resumable, append-only, multi-source news collector that gives every company in `data/gold/ticker_universe.csv` ticker-specific headlines for the last 12 months, in the existing Bronze schema. Then regenerate the Silver sentiment file.

## Current state (verified)

| File | State |
|---|---|
| `data/bronze/newsapi_headlines_raw.csv` | 118 rows, **AAPL only** (Oct 2026). The committed version (git HEAD) had 174 rows for 9 tickers from March 2026. |
| `data/silver/silver_news_sentiment.csv` | 4 rows, MSFT only |
| `data/bronze/newsapi_progress.json` | Resume state written by `newsapi_only.py` (`done_tickers: ["MSFT"]`) |
| `data/gold/ticker_universe.csv` | 519 tickers. Columns: `ticker,company,sector,sub_industry,index` |

**Root cause of the data loss:** `data_preprocessing/ingest.py::fetch_news()` saves through `_save_bronze()`, which calls `df.to_csv(path)` and **overwrites** the cumulative raw file on every pipeline run. Earlier tickers' headlines were wiped.

### Existing code to reuse (do not duplicate)

- `data_preprocessing/newsapi_only.py` handles NewsAPI with resume, URL dedup, a progress file and an optional `--clean`. Reuse its `_save_raw` / dedup / progress patterns.
- `data_preprocessing/historical_news_backfill.py` is a GDELT DOC 2.0 backfill for **one ticker**, normalized to the same schema.
- `data_preprocessing/google_news_backfill.py` is a Google News RSS backfill for **one ticker**.
- `data_preprocessing/clean.py::clean_news()` drops blank titles, applies a relevance gate (`_is_relevant_news_row`), dedups by URL, parses mixed date formats, scores with VADER, and writes `data/silver/silver_news_sentiment.csv` with columns `ticker,date,sentiment_mean,sentiment_std,article_count`.
- `agents/sentiment/finbert.py::_load_raw_news()` reads the Bronze file and keeps a row when `ticker` matches **or** the company-name keywords appear in title + description. It then scores up to 40 most recent headlines with ProsusAI/finbert.

### Bronze schema (must stay compatible)

```
,ticker,company,published_at,title,description,source,author,url
```

- Leading unnamed index column.
- `published_at` is ISO-8601 UTC (`2026-10-31 20:47:45+00:00`).
- You may **add** a trailing `provider` column (`finnhub`, `gdelt`, `google_rss`, `newsapi`). Do not rename or reorder existing columns, because downstream code reads them by name.

## Sources and limits (check against current docs before relying on them)

| Source | Key | Limits (as reported) | Use for |
|---|---|---|---|
| **Finnhub `/api/v1/company-news?symbol=&from=&to=`** | `FINNHUB_API_KEY` (in `.env`, verified working) | 60 calls/min (`X-Ratelimit-Remaining` header); ≥ 12 months of history; US companies; ticker-specific results; **max ~250 articles per response, newest first** | **Primary.** Query each ticker in **1-month windows** over the last 12 months (see "Finnhub windowing" below). |
| GDELT DOC 2.0 (`historical_news_backfill.py`) | none | No published rate limit; rate-limits unpredictably (~1 request / 5 s is safe); article lists cover ~3 months per window; up to 250 records | Fallback for tickers Finnhub returns nothing for |
| Google News RSS (`google_news_backfill.py`) | none | Unofficial; be polite (≥ 2 s between calls) | Last-resort fallback |
| NewsAPI (`newsapi_only.py`) | `NEWS_API_KEY` (already in `.env`) | Free Developer plan: ~100 requests/day, ~1 month back, development use only | Optional recent top-up only. Never needed for coverage. |

### Finnhub windowing (measured 2026-12-01, not assumed)

Finnhub returns **at most ~250 articles per request and always the newest ones**, so a long window silently drops everything older:

| Request | SO | AAPL |
|---|---|---|
| 1 year (2025-12-01 → 2026-12-01) | 248 articles, oldest **2026-10-08** | 250 articles, oldest **2026-11-25** |
| 30 days | 147 | 250 (capped) |
| 7 days | 26 | 250 (capped) |
| Jan 2026 only | 43 (full month) | 245, oldest 2026-01-29 (capped) |

Therefore:

1. Request **calendar-month windows** (12 per ticker).
2. If a response has **≥ 240 items** (treat that as capped), split the window in half and repeat, down to a minimum of **1 day**, but only while the month still has fewer than `--max-per-month` relevant headlines.
3. Keep at most `--max-per-month` headlines per ticker per month (default **50**). Choose them **spread evenly across the month** (sort by time and take evenly spaced items), not just the newest, so that later `as_of` back-tests have news on every date. Store only kept rows.
4. Expected volume: ≤ 519 × 12 × 50 ≈ 310k rows, and in practice fewer, since mid-caps get about 30–150 a month. Make sure `clean_news()` still runs in reasonable time on that volume. Batch the VADER scoring if needed.
5. Call budget: ~6,200 month requests plus splits for mega-caps, about **2 hours at 55 calls/min**. The run must be resumable per ticker-month.

## Requirements

1. **New CLI `data_preprocessing/collect_all_news.py`**:
   ```
   python3 data_preprocessing/collect_all_news.py --months 12 --sources finnhub gdelt google_rss \
       [--tickers AAPL MSFT] [--limit 50] [--min-per-ticker 5] [--max-per-month 50] [--resume/--no-resume] [--dry-run] [--clean]
   ```
   - Tickers come from `data/gold/ticker_universe.csv` (the `company` column gives names).
   - For each ticker, try sources in order. Fall back to the next source only if the ticker still has fewer than `--min-per-ticker` relevant headlines.
2. **Append-only.** Merge new rows into `data/bronze/newsapi_headlines_raw.csv`, dedup by `url` (then by `ticker + normalized title`), and **never drop existing rows**. Write atomically: temp file, then rename.
3. **Resumable.** Keep per-ticker, per-month, per-source progress in `data/bronze/news_collection_progress.json`. A crash or Ctrl+C must lose no completed work, and a rerun continues where it stopped.
4. **Rate limiting and retries.** Use a token bucket per source (Finnhub ≤ 55 calls/min). On HTTP 429 or 5xx, retry with exponential backoff and jitter. A 401/403 stops that source with a clear message.
5. **Secrets.** Read keys from `.env` / `os.environ` only. Never print, log or write a key. If `FINNHUB_API_KEY` is missing, skip Finnhub with a warning and continue with the keyless sources.
6. **Normalization.** Map every provider to the Bronze schema: Finnhub `headline` → `title`, `summary` → `description`, `datetime` (unix) → `published_at` UTC, `source` → `source`, `url` → `url`. Fill `company` from the universe file.
7. **Fix the overwrite bug.** Change `ingest.py::fetch_news()` so it merges into the existing Bronze news file with the same append + dedup logic, instead of overwriting it. Put the shared merge helper in one place and have `newsapi_only.py`, `historical_news_backfill.py`, `google_news_backfill.py` and the new script all use it.
8. **`--clean`.** After collecting, run the existing `clean.clean_news()` to regenerate `data/silver/silver_news_sentiment.csv`.
9. **Coverage report.** Write `data/reports/news_coverage.json` and `.md`. Include, overall and per sector: companies with ≥ 1, ≥ 3 and ≥ 10 relevant headlines (relevance via `clean._is_relevant_news_row`); headlines per provider; date range; and the list of tickers still at 0.
10. **Tests** in `tests/test_news_collection.py`, with all HTTP mocked and no network:
    - normalization of each provider into the Bronze schema;
    - merge never drops existing rows and dedups by URL;
    - resume skips completed ticker/source pairs;
    - 429 triggers a retry with backoff;
    - a capped Finnhub response (≥ 240 items) triggers window splitting, and `--max-per-month` keeps an evenly spread sample;
    - a missing key skips that source without crashing;
    - `ingest.fetch_news` no longer overwrites the file.

## Constraints

- Python in the repo venv (`.venv`, Python 3.14). Use `requests` and `pandas` (already installed). Add no new dependencies unless unavoidable, and if you add one, add it to `requirements.txt`.
- Do **not** modify anything under `data/eval/`, `agents/market/`, `agents/evaluation/` or `models/`, or the Gold risk files.
- Keep the Sentiment Agent's input contract unchanged.
- Run `python3 -m pytest tests -q`. All existing tests must still pass, except the known, unrelated failure `tests/test_feature_priority.py::test_builds_priority_and_freshness_rows_for_all_agents`.

## Acceptance check

1. `python3 data_preprocessing/collect_all_news.py --tickers AAPL MSFT NVDA --months 3 --sources gdelt google_rss --clean` completes without a Finnhub key and appends without losing the existing AAPL rows.
2. With `FINNHUB_API_KEY` set, a full run (`--months 12`) finishes unattended (about 2 hours) and resumes cleanly after an interrupt. Show that SO and AAPL each have headlines in **every one of the 12 months**, not just the last few weeks.
3. `data/reports/news_coverage.md` shows at least 90% of companies with ≥ 3 relevant headlines. Report the real number, even if it is lower.
4. `python3 -c "from agents.sentiment.finbert import run_sentiment_agent as r; print(r('SLB')['claim_type'])"` prints `FINBERT_SENTIMENT_INFERENCE`, not `NO_NEWS_EVIDENCE`.

## Out of scope (note it, do not build it)

The Sentiment Agent scores the 40 **most recent** headlines regardless of date. For later back-testing, sentiment will need an `as_of` filter (`published_at <= as_of`). Mention this in your summary, but do not change `agents/sentiment/` in this task.
