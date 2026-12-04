"""Resumable multi-source, 12-month news collection for the ticker universe."""

from __future__ import annotations

import argparse
import calendar
import json
import random
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from data_preprocessing import clean
from data_preprocessing.ingest import _load_api_key
from data_preprocessing.news_store import merge_news_rows

BRONZE_PATH = PROJECT_ROOT / config.LOCAL_BRONZE / "newsapi_headlines_raw.csv"
PROGRESS_PATH = PROJECT_ROOT / config.LOCAL_BRONZE / "news_collection_progress.json"
UNIVERSE_PATH = PROJECT_ROOT / config.LOCAL_GOLD / "ticker_universe.csv"
REPORTS_PATH = PROJECT_ROOT / config.LOCAL_REPORTS


def _read_progress() -> dict[str, Any]:
    if not PROGRESS_PATH.exists():
        return {"completed": {}, "updated_at": None}
    return json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))


def _save_progress(progress: dict[str, Any]) -> None:
    progress["updated_at"] = datetime.now(timezone.utc).isoformat()
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp = PROGRESS_PATH.with_suffix(".tmp")
    temp.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
    temp.replace(PROGRESS_PATH)


def _universe(tickers: list[str] | None) -> list[dict[str, str]]:
    rows = pd.read_csv(UNIVERSE_PATH).fillna("").to_dict("records")
    wanted = {item.upper() for item in tickers} if tickers else None
    result = []
    for row in rows:
        ticker = str(row.get("ticker", "")).upper().strip()
        if ticker and (wanted is None or ticker in wanted):
            result.append({"ticker": ticker, "company": str(row.get("company", ticker)), "sector": str(row.get("sector", ""))})
    return result


def _month_windows(months: int) -> list[tuple[date, date, str]]:
    today = datetime.now(timezone.utc).date()
    cursor = date(today.year, today.month, 1)
    windows = []
    for _ in range(months):
        previous = cursor - timedelta(days=1)
        start = date(previous.year, previous.month, 1)
        end = date(cursor.year, cursor.month, 1) - timedelta(days=1)
        windows.append((start, end, start.strftime("%Y-%m")))
        cursor = start
    return list(reversed(windows))


def _normalize_finnhub(ticker: str, company: str, articles: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{
        "ticker": ticker, "company": company,
        "published_at": datetime.fromtimestamp(int(item.get("datetime", 0)), tz=timezone.utc).isoformat() if item.get("datetime") else None,
        "title": item.get("headline", ""), "description": item.get("summary", ""),
        "source": item.get("source", "Finnhub"), "author": item.get("author", ""),
        "url": item.get("url", ""), "provider": "finnhub",
    } for item in articles]


def _within_window(rows: Iterable[dict[str, Any]], start: date, end: date) -> list[dict[str, Any]]:
    kept = []
    for row in rows:
        try:
            published = pd.to_datetime(row.get("published_at"), format="mixed", utc=True).date()
        except Exception:
            continue
        if start <= published <= end:
            kept.append(row)
    return kept


FINNHUB_URL = "https://finnhub.io/api/v1/company-news"
FINNHUB_CAP = 240        # a response this large is treated as truncated (Finnhub returns ~250 newest)
SPLIT_CHUNKS = 4         # a capped month is re-queried as 4 sub-windows (~1 week each), once
FLUSH_EVERY = 10         # tickers buffered before a Bronze merge + progress save


class SourceDisabled(RuntimeError):
    """Authorization failed; stop using this source for the rest of the run."""


class RateLimiter:
    """Minimum spacing between call starts (token bucket of size 1)."""

    def __init__(self, per_minute: float) -> None:
        self.interval = 60.0 / per_minute
        self.next_at = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        if now < self.next_at:
            time.sleep(self.next_at - now)
        self.next_at = max(now, self.next_at) + self.interval


FINNHUB_LIMITER = RateLimiter(55)


def _request_with_retry(session: requests.Session, url: str, params: dict[str, Any], retries: int = 5,
                        limiter: RateLimiter | None = None) -> requests.Response:
    for attempt in range(retries):
        if limiter:
            limiter.wait()
        try:
            response = session.get(url, params=params, timeout=30)
        except (requests.ConnectionError, requests.Timeout) as exc:
            if attempt == retries - 1:
                raise RuntimeError(f"network error after retries ({type(exc).__name__})") from None
            time.sleep(min(60, 2 ** attempt) + random.random())
            continue
        if response.status_code in {401, 403}:
            raise SourceDisabled(f"provider authorization failed with HTTP {response.status_code}")
        if response.status_code == 429 or response.status_code >= 500:
            if attempt == retries - 1:
                raise RuntimeError(f"provider request failed with HTTP {response.status_code} after retries")
            time.sleep(min(60, 2 ** (attempt + 1)) + random.random())
            continue
        if response.status_code >= 400:
            raise RuntimeError(f"provider request failed with HTTP {response.status_code}")
        return response
    raise RuntimeError("request retry limit reached")


def _split_days(start: date, end: date, parts: int) -> list[tuple[date, date]]:
    days = (end - start).days + 1
    parts = max(1, min(parts, days))
    bounds = [start + timedelta(days=round(i * days / parts)) for i in range(parts + 1)]
    return [(bounds[i], bounds[i + 1] - timedelta(days=1)) for i in range(parts)]


def _finnhub_window(session: requests.Session, ticker: str, company: str, start: date, end: date,
                    token: str, max_per_month: int, split: bool = True) -> list[dict[str, Any]]:
    params = {"symbol": ticker, "from": start.isoformat(), "to": end.isoformat(), "token": token}
    payload = _request_with_retry(session, FINNHUB_URL, params, limiter=FINNHUB_LIMITER).json()
    articles = payload if isinstance(payload, list) else []
    if split and len(articles) >= FINNHUB_CAP and start < end:
        # Finnhub returns only the newest ~250. Re-query a few sub-windows so the
        # kept sample spans the whole month; one level only, to bound the call budget.
        rows: list[dict[str, Any]] = []
        for sub_start, sub_end in _split_days(start, end, SPLIT_CHUNKS):
            rows.extend(_finnhub_window(session, ticker, company, sub_start, sub_end, token, max_per_month, split=False))
        return rows
    return _within_window(_normalize_finnhub(ticker, company, articles), start, end)


def _even_sample(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    unique = {row.get("url") or f"{row.get('published_at')}|{row.get('title')}" : row for row in rows}
    ordered = sorted(unique.values(), key=lambda row: str(row.get("published_at", "")))
    if len(ordered) <= limit:
        return ordered
    indices = [round(i * (len(ordered) - 1) / (limit - 1)) for i in range(limit)] if limit > 1 else [len(ordered) // 2]
    return [ordered[index] for index in indices]


def _fetch_gdelt(ticker: str, company: str, start: date, end: date) -> list[dict[str, Any]]:
    from data_preprocessing.historical_news_backfill import fetch_gdelt_rows
    rows = fetch_gdelt_rows(
        ticker, company, datetime.combine(start, datetime.min.time(), tzinfo=timezone.utc),
        datetime.combine(end, datetime.max.time(), tzinfo=timezone.utc), 90, 250, 5.0,
    )
    return _within_window([{**row, "provider": "gdelt"} for row in rows], start, end)


def _fetch_google(ticker: str, company: str, start: date, end: date) -> list[dict[str, Any]]:
    from data_preprocessing.google_news_backfill import fetch_google_news_rows
    time.sleep(2.0)
    rows = fetch_google_news_rows(ticker, company, f"{(end - start).days + 1}d")
    return _within_window([{**row, "provider": "google_rss"} for row in rows], start, end)


FALLBACKS = {"gdelt": _fetch_gdelt, "google_rss": _fetch_google}


def _relevant_count(rows: list[dict[str, Any]]) -> int:
    return sum(bool(clean._is_relevant_news_row(pd.Series(row))) for row in rows)


def _coverage_report(universe: list[dict[str, str]], frame: pd.DataFrame) -> tuple[dict[str, Any], str]:
    counts = {ticker: 0 for ticker in [row["ticker"] for row in universe]}
    sector_by_ticker = {row["ticker"]: row.get("sector", "Unknown") or "Unknown" for row in universe}
    if not frame.empty:
        relevant = frame[frame.apply(clean._is_relevant_news_row, axis=1)]
        counts.update(relevant.groupby("ticker").size().to_dict())
    providers = frame.get("provider", pd.Series(dtype=str)).fillna("legacy").value_counts().to_dict() if not frame.empty else {}
    relevant_dates = pd.to_datetime(frame.get("published_at", pd.Series(dtype=str)), format="mixed", utc=True, errors="coerce").dropna() if not frame.empty else pd.Series(dtype="datetime64[ns, UTC]")
    sector_counts: dict[str, dict[str, int]] = {}
    for ticker, count in counts.items():
        sector = sector_by_ticker.get(ticker, "Unknown")
        bucket = sector_counts.setdefault(sector, {"companies": 0, "with_at_least_1": 0, "with_at_least_3": 0, "with_at_least_10": 0})
        bucket["companies"] += 1
        bucket["with_at_least_1"] += count >= 1
        bucket["with_at_least_3"] += count >= 3
        bucket["with_at_least_10"] += count >= 10
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(), "companies": len(universe),
        "companies_with_at_least_1": sum(value >= 1 for value in counts.values()),
        "companies_with_at_least_3": sum(value >= 3 for value in counts.values()),
        "companies_with_at_least_10": sum(value >= 10 for value in counts.values()),
        "headlines_by_provider": providers, "zero_headline_tickers": sorted(ticker for ticker, count in counts.items() if count == 0),
        "headline_counts": dict(sorted(counts.items())),
        "date_range": {"min": relevant_dates.min().date().isoformat() if not relevant_dates.empty else None, "max": relevant_dates.max().date().isoformat() if not relevant_dates.empty else None},
        "coverage_by_sector": sector_counts,
    }
    lines = ["# News Coverage Report", "", f"Generated: {payload['generated_at']}", "", "| Metric | Count |", "|---|---:|",
             f"| Companies | {len(universe)} |", f"| Companies with >=1 relevant headline | {payload['companies_with_at_least_1']} |",
             f"| Companies with >=3 relevant headlines | {payload['companies_with_at_least_3']} |", f"| Companies with >=10 relevant headlines | {payload['companies_with_at_least_10']} |", "", "## Headlines by provider", ""]
    lines += [f"- `{provider}`: {count}" for provider, count in sorted(providers.items())]
    lines += ["", f"Date range: `{payload['date_range']['min'] or 'n/a'}` to `{payload['date_range']['max'] or 'n/a'}`", "", "## Coverage by sector", "", "| Sector | Companies | >=1 | >=3 | >=10 |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {sector} | {values['companies']} | {values['with_at_least_1']} | {values['with_at_least_3']} | {values['with_at_least_10']} |" for sector, values in sorted(sector_counts.items())]
    lines += ["", "## Tickers with zero relevant headlines", "", ", ".join(payload["zero_headline_tickers"]) or "None"]
    return payload, "\n".join(lines) + "\n"


def _is_done(progress: dict[str, Any], key: str) -> bool:
    completed = progress.get("completed", {})
    if key in completed:
        return True
    # Keys from the first version of this script were "TICKER:YYYY-MM" (Finnhub months).
    return key.endswith(":finnhub") and key.rsplit(":", 1)[0] in completed


def _relevant_counts(frame: pd.DataFrame) -> dict[str, int]:
    if frame.empty:
        return {}
    relevant = frame[frame.apply(clean._is_relevant_news_row, axis=1)]
    return relevant.groupby("ticker").size().to_dict()


def collect(tickers: list[str] | None, months: int, sources: list[str], max_per_month: int, min_per_ticker: int,
            resume: bool, dry_run: bool, clean_output: bool) -> pd.DataFrame:
    universe = _universe(tickers)
    active = list(sources)
    token = _load_api_key("FINNHUB_API_KEY") if "finnhub" in active else None
    if "finnhub" in active and not token:
        print("FINNHUB_API_KEY missing; skipping Finnhub and continuing with keyless sources.")
        active.remove("finnhub")
    progress = _read_progress() if resume else {"completed": {}}
    windows = _month_windows(months)
    period_start, period_end = windows[0][0], windows[-1][1]
    existing = pd.read_csv(BRONZE_PATH) if BRONZE_PATH.exists() and any(s in active for s in FALLBACKS) else pd.DataFrame()
    have = _relevant_counts(existing) if not existing.empty else {}
    del existing
    session = requests.Session()

    buffer: list[dict[str, Any]] = []
    pending: dict[str, Any] = {}
    buffered_tickers = 0

    def flush() -> None:
        nonlocal buffer, pending, buffered_tickers
        if buffer:
            merge_news_rows(BRONZE_PATH, buffer)
        if pending:
            # Progress is written only after the rows are safely on disk.
            progress.setdefault("completed", {}).update(pending)
            _save_progress(progress)
        buffer, pending, buffered_tickers = [], {}, 0

    try:
        for index, company_row in enumerate(universe, start=1):
            ticker, company = company_row["ticker"], company_row["company"]
            ticker_rows: list[dict[str, Any]] = []
            if "finnhub" in active:
                for start, end, month in windows:
                    key = f"{ticker}:{month}:finnhub"
                    if resume and _is_done(progress, key):
                        continue
                    if dry_run:
                        print(f"DRY RUN {key}")
                        continue
                    try:
                        month_rows = _even_sample(_finnhub_window(session, ticker, company, start, end, token, max_per_month), max_per_month)
                    except SourceDisabled as exc:
                        print(f"Finnhub disabled for this run: {exc}")
                        active.remove("finnhub")
                        break
                    except Exception as exc:  # not marked done, so a rerun retries it
                        print(f"  {ticker} {month}: finnhub failed ({exc}); will retry on the next run")
                        continue
                    ticker_rows.extend(month_rows)
                    pending[key] = {"rows": len(month_rows)}
            relevant = have.get(ticker, 0) + _relevant_count(ticker_rows)
            for source in [s for s in active if s in FALLBACKS]:
                if relevant >= min_per_ticker:
                    break
                key = f"{ticker}:{source}"
                if resume and _is_done(progress, key):
                    continue
                if dry_run:
                    print(f"DRY RUN {key}")
                    continue
                try:
                    found = FALLBACKS[source](ticker, company, period_start, period_end)
                except Exception as exc:
                    print(f"  {ticker}: {source} failed ({type(exc).__name__}); will retry on the next run")
                    continue
                ticker_rows.extend(found)
                relevant += _relevant_count(found)
                pending[key] = {"rows": len(found)}
            buffer.extend(ticker_rows)
            have[ticker] = relevant
            buffered_tickers += 1
            print(f"[{index}/{len(universe)}] {ticker}: +{len(ticker_rows)} rows, {relevant} relevant")
            if buffered_tickers >= FLUSH_EVERY:
                flush()
    finally:
        flush()

    frame = pd.read_csv(BRONZE_PATH) if BRONZE_PATH.exists() else pd.DataFrame()
    if clean_output and not frame.empty:
        clean.clean_news(frame)
    report, markdown = _coverage_report(universe, frame)
    REPORTS_PATH.mkdir(parents=True, exist_ok=True)
    (REPORTS_PATH / "news_coverage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (REPORTS_PATH / "news_coverage.md").write_text(markdown, encoding="utf-8")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--months", type=int, default=12)
    parser.add_argument("--sources", nargs="+", choices=["finnhub", "gdelt", "google_rss"], default=["finnhub", "gdelt", "google_rss"])
    parser.add_argument("--tickers", nargs="*")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--max-per-month", type=int, default=50)
    parser.add_argument("--min-per-ticker", type=int, default=5)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    collect(args.tickers, args.months, args.sources, args.max_per_month, args.min_per_ticker, args.resume, args.dry_run, args.clean)


if __name__ == "__main__":
    main()
