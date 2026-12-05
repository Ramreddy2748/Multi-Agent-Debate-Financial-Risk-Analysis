"""Refresh price and SEC data so every agent sees the same as-of date.

    python3 -m data_preprocessing.refresh_as_of prices --as-of 2026-11-30
    python3 -m data_preprocessing.refresh_as_of edgar  --as-of 2026-11-30
    python3 -m data_preprocessing.refresh_as_of report --as-of 2026-11-30

Prices: one Yahoo download per ticker from PRICE_START to the as-of date (inclusive). The
window covers every date already in Silver, so no history is lost, and the whole series is
re-adjusted consistently. Static Yahoo "info" fields (P/E, market cap, ...) are carried over
from the existing Silver file instead of calling Yahoo's info endpoint (rate-limited, and it
would return today's values rather than the as-of date's); the 52-week high / low are
computed from the downloaded prices as of the as-of date. Cleaning reuses clean.clean_prices.

SEC: re-download companyfacts, keep only filings with ``filed`` <= as-of (no look-ahead),
then reuse clean.clean_edgar.

Tickers with no new data keep their existing Silver file; ``report`` lists them.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

import config
from data_preprocessing import clean, ingest

log = logging.getLogger("refresh_as_of")
SILVER = Path(config.LOCAL_SILVER)
PRICE_START = "2025-03-01"  # earliest start of any existing Silver price file
STATIC_COLS = ["pe_ratio", "eps", "debt_to_equity", "beta", "sector", "industry", "long_name"]
USD_M_COLS = {"market_cap_usd_m": "market_cap", "revenue_ttm_usd_m": "revenue_ttm"}


def silver_tickers(prefix: str) -> list[str]:
    return sorted(Path(p).stem.replace(prefix, "") for p in glob.glob(str(SILVER / f"{prefix}*.csv")))


def _bronze_like(hist: pd.DataFrame, ticker: str, old: pd.DataFrame | None, as_of: str) -> pd.DataFrame:
    hist = hist.copy()
    hist.index = pd.to_datetime(hist.index).tz_localize(None)
    hist.index.name = "date"
    hist = hist[hist.index <= pd.Timestamp(as_of)]
    if old is not None and len(old.dropna(subset=["date"])):  # same history as before, plus the new dates
        hist = hist[hist.index >= pd.Timestamp(str(old["date"].dropna().min())[:10])]
    hist["ticker"] = ticker
    last = old.iloc[-1] if old is not None and len(old) else None
    for col in STATIC_COLS:
        hist[col] = last.get(col) if last is not None else None
    for usd_m, raw in USD_M_COLS.items():  # standardize_formats divides by 1e6 again
        value = last.get(usd_m) if last is not None else None
        hist[raw] = float(value) * 1e6 if value is not None and pd.notna(value) else None
    year = hist[hist.index > pd.Timestamp(as_of) - pd.Timedelta(days=365)]
    hist["52w_high"] = float(year["High"].max())
    hist["52w_low"] = float(year["Low"].min())
    return hist


def refresh_prices(as_of: str, tickers: list[str], chunk: int = 40) -> dict[str, list[str]]:
    import yfinance as yf

    end = (date.fromisoformat(as_of) + timedelta(days=1)).isoformat()  # yfinance end is exclusive
    done, empty = [], []
    for i in range(0, len(tickers), chunk):
        batch = tickers[i:i + chunk]
        frames = yf.download(batch, start=PRICE_START, end=end, group_by="ticker", auto_adjust=True,
                             actions=True, progress=False, threads=True)
        for t in batch:
            try:
                hist = frames[t] if len(batch) > 1 else frames
                hist = hist.dropna(subset=["Close"])
            except KeyError:
                hist = pd.DataFrame()
            if hist.empty or str(hist.index.max().date()) < as_of[:7]:  # nothing in the as-of month
                empty.append(t)
                continue
            old_path = SILVER / f"silver_prices_{t}.csv"
            old = pd.read_csv(old_path) if old_path.exists() else None
            cleaned = clean.clean_prices({t: _bronze_like(hist, t, old, as_of)})[t]
            if old is not None and set(old.columns) - {"date"} <= set(cleaned.columns):
                # keep the old column order (clean.py appends columns in a different order)
                cleaned = cleaned[[c for c in old.columns if c != "date"]]
                clean._save_silver(cleaned, f"silver_prices_{t}.csv")
                clean._save_silver_parquet(cleaned, f"silver_prices_{t}.parquet")
            done.append(t)
        log.info("prices %d/%d (no data: %d)", min(i + chunk, len(tickers)), len(tickers), len(empty))
        time.sleep(1.0)
    return {"refreshed": done, "no_new_data": empty}


# Each output field -> XBRL tags tried in order (companies switch tags over the years:
# e.g. Mondelez stopped using LongTermDebt after 2019 and CashAndCashEquivalentsAtCarryingValue
# after 2012, so the old pipeline, which dropped rows with >20% missing fields, kept 2019 as
# its "latest" annual report).
EDGAR_FIELDS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet"],
    "revenue_alt": ["RevenueFromContractWithCustomerExcludingAssessedTax"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "total_assets": ["Assets"],
    "total_liabilities": ["Liabilities"],
    "stockholders_equity": ["StockholdersEquity",
                            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue",
             "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", "Cash"],
    "long_term_debt": ["LongTermDebt", "LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations"],
    "shares_outstanding": ["CommonStockSharesOutstanding"],
}
FLOW_FIELDS = {"revenue", "revenue_alt", "net_income", "operating_income"}  # need a ~1-year duration
SILVER_EDGAR_COLUMNS = ["ticker", "company", "end_date", "form", "filed", "cash_usd_m", "long_term_debt",
                        "net_income_usd_m", "operating_income_usd_m", "revenue", "revenue_alt",
                        "shares_outstanding", "stockholders_equity_usd_m", "total_assets_usd_m",
                        "total_liabilities_usd_m"]
ANNUAL_FORMS = {"10-K", "20-F", "40-F"}


def _annual_facts(us_gaap: dict, tags: list[str], flow: bool, as_of: str) -> dict[str, tuple[float, str, str]]:
    """{period end: (value, filed, form)} from the first tag that has data for that period.

    Point-in-time: only facts filed on or before ``as_of``; for each period the ORIGINAL
    (earliest-filed) value is kept, so a back-test never sees a later restatement.
    """
    out: dict[str, tuple[float, str, str]] = {}
    for tag in tags:
        units = us_gaap.get(tag, {}).get("units", {})
        for fact in units.get("USD", units.get("shares", [])):
            if fact.get("form") not in ANNUAL_FORMS or fact.get("val") is None:
                continue
            filed, end = str(fact.get("filed", "")), str(fact.get("end", ""))
            if not filed or filed > as_of or not end:
                continue
            if flow:
                start = fact.get("start")
                if not start or not 350 <= (date.fromisoformat(end) - date.fromisoformat(start)).days <= 380:
                    continue  # skip quarterly / multi-year values reported inside a 10-K
            if end in out and out[end][2] == "tag_done":
                continue
            if end not in out or filed < out[end][1]:
                out[end] = (float(fact["val"]), filed, str(fact.get("form")))
        # periods filled by an earlier (preferred) tag are not overridden by later tags
        out = {k: (v[0], v[1], "tag_done") if v[2] != "tag_done" else v for k, v in out.items()}
    return out


def edgar_frame(facts: dict, ticker: str, as_of: str) -> pd.DataFrame:
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    company = facts.get("entityName", ticker)
    by_field = {f: _annual_facts(us_gaap, tags, f in FLOW_FIELDS, as_of) for f, tags in EDGAR_FIELDS.items()}
    # Fiscal year ends: periods with an annual flow value (revenue or net income).
    year_ends = sorted(set(by_field["net_income"]) | set(by_field["revenue"]))
    rows = []
    for end in year_ends:
        vals = {f: by_field[f].get(end) for f in EDGAR_FIELDS}
        present = [v for v in vals.values() if v]
        assets, equity = vals["total_assets"], vals["stockholders_equity"]
        liabilities = vals["total_liabilities"][0] if vals["total_liabilities"] else (
            assets[0] - equity[0] if assets and equity else None)
        m = lambda v: v[0] / 1e6 if v else None  # noqa: E731 - USD millions
        r = lambda v: v[0] if v else None  # noqa: E731 - raw dollars / shares (pipeline convention)
        rows.append({
            "ticker": ticker, "company": company, "end_date": end, "form": "10-K",
            "filed": max(v[1] for v in present),  # every value in the row was public by then
            "cash_usd_m": m(vals["cash"]), "long_term_debt": r(vals["long_term_debt"]),
            "net_income_usd_m": m(vals["net_income"]), "operating_income_usd_m": m(vals["operating_income"]),
            "revenue": r(vals["revenue"]), "revenue_alt": r(vals["revenue_alt"]),
            "shares_outstanding": r(vals["shares_outstanding"]),
            "stockholders_equity_usd_m": m(equity), "total_assets_usd_m": m(assets),
            "total_liabilities_usd_m": None if liabilities is None else liabilities / 1e6,
        })
    return pd.DataFrame(rows, columns=SILVER_EDGAR_COLUMNS)


def refresh_edgar(as_of: str, tickers: list[str]) -> dict[str, list[str]]:
    cik_map = ingest._get_cik_map()
    done, failed = [], []
    for i, t in enumerate(tickers):
        cik = cik_map.get(t.upper()) or cik_map.get(t.upper().replace("-", "."))
        if not cik:
            failed.append(t)
            continue
        try:
            resp = ingest.SESSION.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json",
                                      headers=ingest.EDGAR_HEADERS, timeout=30)
            resp.raise_for_status()
            frame = edgar_frame(resp.json(), t, as_of)
        except Exception as exc:  # keep the existing Silver file for this ticker
            log.warning("SEC %s failed: %s", t, exc)
            failed.append(t)
            continue
        if frame.empty:
            failed.append(t)
            continue
        frame.to_csv(SILVER / f"silver_edgar_{t}.csv", index=False)
        done.append(t)
        if (i + 1) % 50 == 0:
            log.info("SEC %d/%d (failed %d)", i + 1, len(tickers), len(failed))
        time.sleep(0.15)  # SEC fair-access limit is 10 requests / second
    return {"refreshed": done, "failed": failed}


def report(as_of: str) -> dict:
    last_price = {}
    for t in silver_tickers("silver_prices_"):
        d = pd.read_csv(SILVER / f"silver_prices_{t}.csv", usecols=["date"])
        last_price[t] = str(pd.to_datetime(d["date"]).max().date())
    ends = {}
    for t in silver_tickers("silver_edgar_"):
        d = pd.read_csv(SILVER / f"silver_edgar_{t}.csv", usecols=["end_date", "filed"])
        d = d[pd.to_datetime(d["filed"]) <= pd.Timestamp(as_of)]
        if len(d):
            ends[t] = str(pd.to_datetime(d["end_date"]).max().date())
    lp, ed = pd.Series(last_price), pd.to_datetime(pd.Series(ends))
    age_days = (pd.Timestamp(as_of) - ed).dt.days
    return {
        "as_of": as_of,
        "prices_companies": len(lp),
        "prices_on_as_of": int((lp == as_of).sum()),
        "prices_not_on_as_of": sorted(lp[lp != as_of].index.tolist()),
        "sec_companies": len(ed),
        "sec_latest_period_end": {"min": str(ed.min().date()), "median": str(ed.median().date()), "max": str(ed.max().date())},
        "sec_older_than_15_months": int((age_days > 456).sum()),
        "sec_older_than_15_months_tickers": sorted(age_days[age_days > 456].index.tolist()),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["prices", "edgar", "report"])
    ap.add_argument("--as-of", required=True)
    ap.add_argument("--tickers", nargs="*", default=None)
    args = ap.parse_args()
    if args.command == "prices":
        out = refresh_prices(args.as_of, args.tickers or silver_tickers("silver_prices_"))
    elif args.command == "edgar":
        out = refresh_edgar(args.as_of, args.tickers or silver_tickers("silver_edgar_"))
    else:
        out = report(args.as_of)
    path = Path(config.LOCAL_GOLD) / f"refresh_{args.command}_{args.as_of}.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    summary = {k: (len(v) if isinstance(v, list) and len(v) > 12 else v) for k, v in out.items()}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[1])
    main()
