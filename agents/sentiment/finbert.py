"""Sentiment Agent using NewsAPI headlines and ProsusAI/finbert."""

from __future__ import annotations

from agents.model_lock import MODEL_LOCK, locked

import csv
import argparse
import bisect
import json
import math
import os
import re
import statistics
from pathlib import Path
from typing import Any, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BRONZE_DIR = PROJECT_ROOT / "data" / "bronze"
SILVER_DIR = PROJECT_ROOT / "data" / "silver"

_SENTIMENT_FINBERT_RUNTIME: dict[str, Any] | None = None
_SENTIMENT_FINBERT_LAST_ERROR: str | None = None


def _safe_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if value is None or value == "":
            return default
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return default
        return number
    except Exception:
        return default


def _label_from_score(score: float) -> str:
    if score <= 3.5:
        return "LOW"
    if score <= 6.0:
        return "MODERATE"
    return "HIGH"


def _clamp_score(score: float) -> float:
    return round(max(1.0, min(10.0, float(score))), 2)


def _coverage_adjusted_score(raw_score: float, article_count: int) -> tuple[Optional[float], str]:
    """Shrink sparse headline signals toward neutral instead of overclaiming."""
    count = max(0, int(article_count))
    if count == 0:
        return None, "NO_EVIDENCE"
    coverage = "VERY_LOW_COVERAGE" if count < 3 else "LIMITED_COVERAGE" if count < 10 else "ADEQUATE_COVERAGE"
    evidence_weight = min(1.0, count / 10.0)
    adjusted = 5.0 + (_clamp_score(raw_score) - 5.0) * evidence_weight
    return _clamp_score(adjusted), coverage


def _coverage_confidence(raw_confidence: float, article_count: int) -> float:
    """Cap headline confidence until enough independent articles are available."""
    count = max(0, int(article_count))
    cap = 0.0 if count == 0 else 0.35 if count < 3 else 0.65 if count < 10 else 1.0
    return round(min(max(0.0, float(raw_confidence)), cap), 2)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


NEWS_FINANCE_TERMS = {
    "stock", "stocks", "share", "shares", "earnings", "revenue", "profit", "profits",
    "guidance", "analyst", "upgrade", "downgrade", "price target", "market", "markets",
    "nasdaq", "nyse", "investor", "investors", "dividend", "forecast", "quarter",
    "sales", "eps", "valuation", "buy", "sell", "hold", "outperform", "underperform",
}

COMPANY_STOP_WORDS = {
    "a", "an", "and", "co", "company", "corp", "corporation", "group", "holdings",
    "inc", "incorporated", "limited", "llc", "lp", "ltd", "n", "plc", "sa", "the",
}


def _tokens(value: Any) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(value or "").lower()))


# Words too common to identify a company on their own ("Advanced Micro Devices" must not
# match every headline containing "advanced"). Such a name needs its leading phrase instead.
GENERIC_NAME_WORDS = {
    "advanced", "air", "alliance", "american", "analog", "applied", "bank", "brands", "capital",
    "communications", "data", "devices", "digital", "electric", "electronics", "energy", "entertainment",
    "equity", "financial", "first", "food", "foods", "general", "global", "health", "healthcare",
    "home", "industries", "insurance", "international", "investment", "life", "management", "market",
    "medical", "micro", "motor", "motors", "national", "networks", "new", "north", "oil", "pacific",
    "partners", "power", "properties", "realty", "resources", "royal", "sciences", "services",
    "solutions", "southern", "standard", "state", "systems", "technologies", "technology", "trust",
    "united", "universal", "water", "west", "world",
}


def _company_keywords(company: Any) -> set[str]:
    return {token for token in _tokens(company) if len(token) >= 3 and token not in COMPANY_STOP_WORDS}


def _name_core(company: Any) -> list[str]:
    """Ordered name tokens without legal suffixes: 'Advanced Micro Devices, Inc.' -> [advanced, micro, devices]."""
    return [t for t in re.findall(r"[a-z0-9]+", str(company or "").lower()) if t not in COMPANY_STOP_WORDS]


def _name_hit(text: str, company: Any) -> bool:
    """True when ``text`` names the company: its leading two-word phrase, or a distinctive first word."""
    core = _name_core(company)
    if not core:
        return False
    first = core[0]
    if len(core) >= 2 and re.search(rf"(?<![a-z0-9]){re.escape(first)}\W+{re.escape(core[1])}(?![a-z0-9])", text):
        return True
    distinctive = len(first) >= 3 and first not in GENERIC_NAME_WORDS
    return distinctive and bool(re.search(rf"(?<![a-z0-9]){re.escape(first)}(?![a-z0-9])", text))


def _is_relevant_news(row: dict[str, str], ticker: str) -> bool:
    text = f"{row.get('title', '')} {row.get('description', '')}".lower()
    source = str(row.get("source", "") or "").lower()
    ticker_hit = bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(ticker.lower())}(?![A-Za-z0-9])", text))
    explicit_ticker_market_hit = bool(
        re.search(rf"(\({re.escape(ticker.lower())}\)|{re.escape(ticker.lower())}\s+stock|stock\s+{re.escape(ticker.lower())})", text)
    )
    finance_hit = any(term in text or term in source for term in NEWS_FINANCE_TERMS)
    names = [n for n in str(row.get("company", "") or "").split("|") if n.strip()]
    if finance_hit and any(_name_hit(text, name) for name in names):
        return True
    if len(ticker) <= 3 and not explicit_ticker_market_hit:
        return False
    return ticker_hit and finance_hit


def _company_name_for_ticker(ticker: str) -> str:
    """Resolve a company alias from persisted Silver price metadata."""
    rows = _read_csv(SILVER_DIR / f"silver_prices_{ticker.upper()}.csv")
    if not rows:
        return ticker
    latest = rows[-1]
    return str(latest.get("long_name") or latest.get("company") or ticker).strip()


_FILE_CACHE: dict[str, tuple[tuple[float, int], Any]] = {}


def _cached(path: Path, build):
    """Parse a file once and rebuild only when its mtime or size changes."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return build([])
    signature = (stat.st_mtime, stat.st_size)
    key = str(path)
    hit = _FILE_CACHE.get(key)
    if hit is None or hit[0] != signature:
        hit = (signature, build(_read_csv(path)))
        _FILE_CACHE[key] = hit
    return hit[1]


_MOJIBAKE = re.compile(r"[\xc2-\xf4][\x80-\xbf]+")


def fix_mojibake(text: str) -> str:
    """Undo UTF-8 text that was decoded as Latin-1 upstream ("Appaloosaâ\\x80\\x99s" -> "Appaloosa’s")."""
    def repair(match: re.Match) -> str:
        try:
            return match.group(0).encode("latin-1").decode("utf-8")
        except UnicodeError:
            return match.group(0)
    return _MOJIBAKE.sub(repair, text) if text else text


def _build_news_index(rows: list[dict[str, str]]) -> dict[str, Any]:
    kept = [row for row in rows if row.get("title")]
    for row in kept:
        for field in ("title", "description"):
            if row.get(field):
                row[field] = fix_mojibake(row[field])
    # Newlines inside a headline would let a match span rows; flatten them.
    texts = [f"{row.get('title', '')} {row.get('description', '')}".lower().replace("\n", " ") for row in kept]
    starts, offset = [], 0
    for text in texts:
        starts.append(offset)
        offset += len(text) + 1
    own: dict[str, list[int]] = {}
    for i, row in enumerate(kept):
        own.setdefault(str(row.get("ticker", "")).upper().strip(), []).append(i)
    return {
        "rows": kept,
        "texts": texts,
        "blob": "\n".join(texts),   # one string: a single regex pass finds company mentions
        "starts": starts,
        "own": own,                  # ticker -> row indices labelled with that ticker
        "by_ticker": {},             # ticker -> relevant rows, newest first (filled lazily)
    }


def _build_silver_index(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get("ticker", "")).upper(), []).append(row)
    return grouped


def _as_of_cutoff(as_of: Any) -> Optional[str]:
    """ISO cutoff string; a bare date includes that whole day (UTC)."""
    if as_of in (None, ""):
        return None
    text = str(as_of).strip()
    return f"{text[:10]}T23:59:59Z" if len(text) <= 10 else text


def _relevant_rows_for(ticker: str) -> list[dict[str, str]]:
    index = _cached(BRONZE_DIR / "newsapi_headlines_raw.csv", _build_news_index)
    if ticker in index["by_ticker"]:
        return index["by_ticker"][ticker]
    company_name = _company_name_for_ticker(ticker)
    candidates = set(index["own"].get(ticker, []))
    starts = index["starts"]
    candidates.update(bisect.bisect_right(starts, pos) - 1
                      for keyword in _company_keywords(company_name)
                      for pos in _whole_token_positions(index["blob"], keyword))
    rows = []
    for i in sorted(candidates):
        row = index["rows"][i]
        # Include the resolved alias when a source omitted or mislabeled the
        # company column, then apply the normal finance-language relevance gate.
        # A row collected for another ticker keeps only this company's name: its own
        # company column ("Kroger") must not make it relevant here.
        candidate = dict(row)
        own_row = str(row.get("ticker", "")).upper().strip() in {ticker, ""}
        candidate["company"] = f"{row.get('company', '')}|{company_name}" if own_row else company_name
        if _is_relevant_news(candidate, ticker):
            rows.append(row)
    rows.sort(key=lambda row: _published_key(row.get("published_at")), reverse=True)
    # One article is stored once per company it was collected for (the same Sequoia
    # 13F story sits under ACN, ALGN, ELV, ...). Name matching finds every copy, so
    # without this one article would be scored and counted several times.
    seen: set[str] = set()
    unique = []
    for row in rows:
        keys = {f"url:{row.get('url', '').strip()}" if row.get("url", "").strip() else "",
                f"title:{' '.join(str(row.get('title', '')).lower().split())}"} - {"", "title:"}
        if keys & seen:
            continue
        seen |= keys
        unique.append(row)
    index["by_ticker"][ticker] = unique
    return unique


def _whole_token_positions(blob: str, token: str):
    """Start offsets of ``token`` as a whole [a-z0-9]+ token (same rule as _tokens).

    str.find runs in C and is ~20x faster than a regex over the 50+ MB news text.
    """
    def word_char(ch: str) -> bool:
        return ch.isascii() and ch.isalnum()

    pos = blob.find(token)
    while pos != -1:
        end = pos + len(token)
        if (pos == 0 or not word_char(blob[pos - 1])) and (end == len(blob) or not word_char(blob[end])):
            yield pos
        pos = blob.find(token, end)


def _published_key(value: Any) -> str:
    """Comparable UTC ISO string for the mixed timestamp formats in Bronze."""
    text = str(value or "").strip().replace(" ", "T")
    if text.endswith("+00:00"):
        text = text[:-6] + "Z"
    return text


def _load_raw_news(ticker: str, limit: int = 40, as_of: Any = None) -> list[dict[str, str]]:
    rows = _relevant_rows_for(ticker.upper())
    cutoff = _as_of_cutoff(as_of)
    if cutoff:
        rows = [row for row in rows if _published_key(row.get("published_at")) <= cutoff]
    return rows[:limit]


@locked
def _load_sentiment_finbert_runtime() -> dict[str, Any] | None:
    global _SENTIMENT_FINBERT_RUNTIME, _SENTIMENT_FINBERT_LAST_ERROR
    _SENTIMENT_FINBERT_LAST_ERROR = None
    if _SENTIMENT_FINBERT_RUNTIME is not None:
        return _SENTIMENT_FINBERT_RUNTIME

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except Exception as exc:
        _SENTIMENT_FINBERT_LAST_ERROR = f"Missing FinBERT sentiment dependency: {exc}"
        return None

    try:
        model_name = os.getenv("SENTIMENT_FINBERT_MODEL", "ProsusAI/finbert")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        requested_device = os.getenv("MODEL_DEVICE", "auto").lower().strip()
        device = requested_device if requested_device in {"cpu", "cuda", "mps"} else (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
            else "cpu"
        )
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        if device == "mps" and not bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
            device = "cpu"
        model = model.to(device)
        model.eval()
        id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
        _SENTIMENT_FINBERT_RUNTIME = {
            "tokenizer": tokenizer,
            "model": model,
            "device": device,
            "id2label": id2label,
            "model_name": model_name,
        }
        return _SENTIMENT_FINBERT_RUNTIME
    except Exception as exc:
        _SENTIMENT_FINBERT_LAST_ERROR = f"Failed to load FinBERT sentiment runtime: {type(exc).__name__}: {exc}"
        return None


# Sentence breaks only. Colons and dashes usually join one story ("Chip Stocks Rip Higher:
# Analyst Says ..."), and a cut-off fragment misleads FinBERT. The 3-character lookbehind
# keeps abbreviations such as "U.S." together. Semicolons do separate independent
# statements ("the fund's portfolio fell to $6.14B; Alphabet stayed largest at 12%"),
# so they split too and only the part about the company is scored.
_CLAUSE_SPLIT = re.compile(r"(?<=[A-Za-z0-9)]{3}[.!?])\s+|;\s+")


def _mentions_target(text: str, ticker: str, company: str) -> bool:
    low = text.lower()
    if re.search(rf"(?<![a-z0-9]){re.escape(ticker.lower())}(?![a-z0-9])", low):
        return True
    return _name_hit(low, company)


def _focus_on_target(row: dict[str, str], ticker: str, company: str) -> tuple[str, bool]:
    """Read the headline first and keep only the parts about this company.

    "Jensen Huang Returns to NVIDIA. Why Apple, Broadcom ... Could Be Under Pressure"
    is upbeat for NVIDIA but negative for Apple. Scoring the whole line gives Apple a
    POSITIVE label, so for Apple only the second clause is sent to FinBERT.
    Returns (text to score, True when the text was narrowed).
    """
    parts = [p.strip() for field in (row.get("title", ""), row.get("description", ""))
             for p in _CLAUSE_SPLIT.split(str(field or "")) if p and p.strip()]
    if not parts:
        return "", False
    about = [p for p in parts if _mentions_target(p, ticker, company)]
    def join(items: list[str]) -> str:
        return " ".join(p if p[-1] in ".!?" else p + "." for p in items)

    if about and len(about) < len(parts):
        return join(about), True
    return join(parts), False


def _headline_candidates(row: dict[str, str], ticker: str, company: str) -> list[tuple[str, bool]]:
    """Texts to score, in priority order: the first one FinBERT does not call neutral wins.

    When the headline names the company, the headline is the article's point and the
    description is background: "Meta Could Be One of the Biggest AI Winners" (POSITIVE 0.78)
    was rated NEGATIVE because the description's "Meta shed 17% in a month" (NEGATIVE 0.97)
    was scored with it. So the headline is scored alone and the description's sentences
    about the company are used only if the headline is neutral. Headlines that do not
    name the company keep ``_focus_on_target``.
    """
    split = lambda field: [p.strip() for p in _CLAUSE_SPLIT.split(str(row.get(field) or "")) if p and p.strip()]
    title, desc = split("title"), split("description")
    title_about = [p for p in title if _mentions_target(p, ticker, company)]
    if not title_about:
        return [_focus_on_target(row, ticker, company)]
    join = lambda items: " ".join(p if p[-1] in ".!?" else p + "." for p in items)
    # "focused": True = only the sentences about the company; "headline" = the headline alone.
    candidates = [(join(title_about), True if len(title_about) < len(title) else "headline" if desc else False)]
    desc_about = [p for p in desc if _mentions_target(p, ticker, company)]
    if desc_about:
        candidates.append((join(desc_about), True))
    return candidates


def _score_headlines_with_finbert(
    news_rows: list[dict[str, str]], ticker: str = "", company: str = ""
) -> dict[str, Any] | None:
    runtime = _load_sentiment_finbert_runtime()
    if runtime is None:
        return None

    try:
        import torch

        tokenizer = runtime["tokenizer"]
        model = runtime["model"]
        device = runtime["device"]
        id2label = runtime["id2label"]
        scored = []
        pairs = []
        for row in news_rows:
            if ticker:
                candidates = [c for c in _headline_candidates(row, ticker, company or ticker) if c[0]]
            else:
                text = ". ".join(part for part in [row.get("title", ""), row.get("description", "")] if part).strip()
                candidates = [(text, False)] if text else []
            if candidates:
                pairs.append((row, candidates))
        if not pairs:
            return {"items": [], "model_name": runtime["model_name"]}
        cache = runtime.setdefault("prob_cache", {})
        todo = list(dict.fromkeys(text for _, cands in pairs for text, _ in cands if text not in cache))
        if todo:
            # One padded batch instead of one forward pass per headline; each
            # headline's probabilities are cached, so repeat requests are free.
            inputs = tokenizer(todo, return_tensors="pt", truncation=True, max_length=192, padding=True).to(device)
            with MODEL_LOCK, torch.no_grad():
                batch_probs = torch.softmax(model(**inputs).logits, dim=-1).detach().cpu().tolist()
            cache.update(zip(todo, batch_probs))
        def top(text: str) -> tuple[int, str]:
            probs = cache[text]
            idx = max(range(len(probs)), key=lambda i: probs[i])
            return idx, id2label.get(idx, str(idx)).lower()

        for row, candidates in pairs:
            text, focused = next(((t, f) for t, f in candidates if top(t)[1] != "neutral"), candidates[0])
            probs = cache[text]
            label_idx, label = top(text)
            sentiment_value = 1.0 if label == "positive" else -1.0 if label == "negative" else 0.0
            scored.append({
                "title": row.get("title", ""),
                "source": row.get("source", ""),
                "published_at": row.get("published_at", ""),
                "url": row.get("url", ""),
                "label": label.upper(),
                "confidence": round(float(probs[label_idx]), 4),
                "sentiment_value": sentiment_value,
                "scored_text": text,
                "focused": focused,
            })
        return {"items": scored, "model_name": runtime["model_name"]}
    except Exception as exc:
        global _SENTIMENT_FINBERT_LAST_ERROR
        _SENTIMENT_FINBERT_LAST_ERROR = f"FinBERT sentiment inference failed: {type(exc).__name__}: {exc}"
        return None


def _headline_summary(scored: list[dict[str, Any]], target_label: str, limit: int = 3) -> list[str]:
    matches = [item for item in scored if item.get("label") == target_label]
    matches.sort(key=lambda item: float(item.get("confidence") or 0.0), reverse=True)
    lines = []
    for item in matches[:limit]:
        line = f"{item.get('label')} headline ({item.get('source') or 'unknown'}): {item.get('title')}"
        if item.get("focused") == "headline":
            line += " (rated the headline only)"
        elif item.get("focused"):
            line += f' (rated only the part about this company: "{item.get("scored_text")}")'
        lines.append(line)
    return lines


def run_sentiment_agent(ticker: str, company_name: Optional[str] = None, as_of: Any = None) -> dict[str, Any]:
    """News sentiment specialist agent backed by ProsusAI/finbert.

    ``as_of`` (date or ISO timestamp) restricts evidence to headlines published
    on or before it, so back-tests never see future news. ``None`` = latest.
    """
    ticker = ticker.upper()
    news_rows = _load_raw_news(ticker, as_of=as_of)
    silver_rows = _cached(SILVER_DIR / "silver_news_sentiment.csv", _build_silver_index).get(ticker, [])
    if as_of not in (None, ""):
        silver_rows = [row for row in silver_rows if str(row.get("date", ""))[:10] <= str(as_of)[:10]]

    if not news_rows and not silver_rows:
        return {
            "agent": "Sentiment Agent",
            "ticker": ticker,
            "company": company_name or ticker,
            "risk_score": None,
            "risk_label": "UNAVAILABLE",
            "confidence": 0.0,
            "claim_type": "NO_NEWS_EVIDENCE",
            "model_name": "ProsusAI/finbert",
            "metrics": {
                "article_count": 0,
                "finbert_positive": 0,
                "finbert_neutral": 0,
                "finbert_negative": 0,
                "avg_finbert_sentiment": None,
                "coverage_status": "NO_EVIDENCE",
            },
            "evidence": [f"No NewsAPI headlines found for {ticker}; sentiment risk cannot be model-scored."],
            "positive_signals": [],
            "negative_signals": ["News sentiment coverage is unavailable for this ticker."],
            "overall_assessment": "Sentiment risk is unavailable because no ticker-specific headlines were found; it is excluded from the final score.",
        }

    target_name = company_name or _company_name_for_ticker(ticker)
    finbert = _score_headlines_with_finbert(news_rows, ticker, target_name) if news_rows else None
    scored = finbert.get("items", []) if finbert else []

    if scored:
        positive_count = sum(1 for item in scored if item.get("label") == "POSITIVE")
        negative_count = sum(1 for item in scored if item.get("label") == "NEGATIVE")
        neutral_count = sum(1 for item in scored if item.get("label") == "NEUTRAL")
        avg_sentiment = statistics.mean(float(item.get("sentiment_value") or 0.0) for item in scored)
        raw_confidence = statistics.mean(float(item.get("confidence") or 0.0) for item in scored)
        raw_score = _clamp_score(5.0 - avg_sentiment * 3.0 + min(negative_count / max(len(scored), 1), 1.0) * 2.0)
        score, coverage_status = _coverage_adjusted_score(raw_score, len(scored))
        confidence = _coverage_confidence(raw_confidence, len(scored))
        positive_headlines = _headline_summary(scored, "POSITIVE")
        negative_headlines = _headline_summary(scored, "NEGATIVE")
        evidence = [
            f"FinBERT scored {len(scored)} recent NewsAPI headlines for {ticker}.",
            f"Headline sentiment mix: {positive_count} positive, {neutral_count} neutral, {negative_count} negative.",
            f"Average FinBERT sentiment value is {avg_sentiment:.3f}.",
        ]
        evidence.extend((negative_headlines + positive_headlines)[:4])
        return {
            "agent": "Sentiment Agent",
            "ticker": ticker,
            "company": company_name or ticker,
            "risk_score": score,
            "risk_label": _label_from_score(score),
            "confidence": confidence,
            "claim_type": "FINBERT_SENTIMENT_INFERENCE",
            "model_name": finbert.get("model_name", "ProsusAI/finbert"),
            "metrics": {
                "article_count": len(scored),
                "finbert_positive": positive_count,
                "finbert_neutral": neutral_count,
                "finbert_negative": negative_count,
                "avg_finbert_sentiment": round(avg_sentiment, 4),
                "raw_risk_score": raw_score,
                "coverage_status": coverage_status,
                "as_of": str(as_of) if as_of not in (None, "") else None,
                "newest_headline_at": news_rows[0].get("published_at") if news_rows else None,
                "oldest_headline_at": news_rows[-1].get("published_at") if news_rows else None,
            },
            "evidence": evidence,
            "positive_signals": positive_headlines[:3],
            "negative_signals": negative_headlines[:3],
            "top_positive_headlines": positive_headlines,
            "top_negative_headlines": negative_headlines,
            "overall_assessment": f"News sentiment risk is {_label_from_score(score)} after coverage adjustment; raw FinBERT signal was {raw_score:.2f} from {len(scored)} headline(s).",
        }

    avg_vader = statistics.mean(
        _safe_float(row.get("sentiment_mean"), 0.0) or 0.0 for row in silver_rows
    ) if silver_rows else 0.0
    article_count = sum(int(_safe_float(row.get("article_count"), 0) or 0) for row in silver_rows)
    if article_count <= 0:
        return {
            "agent": "Sentiment Agent",
            "ticker": ticker,
            "company": company_name or ticker,
            "risk_score": None,
            "risk_label": "UNAVAILABLE",
            "confidence": 0.0,
            "claim_type": "NO_NEWS_EVIDENCE",
            "model_name": "ProsusAI/finbert; no-news abstention",
            "metrics": {
                "article_count": 0,
                "finbert_positive": 0,
                "finbert_neutral": 0,
                "finbert_negative": 0,
                "avg_finbert_sentiment": None,
                "coverage_status": "NO_EVIDENCE",
            },
            "evidence": [f"No usable NewsAPI headlines found for {ticker}; sentiment risk is not scored."],
            "positive_signals": [],
            "negative_signals": ["News sentiment coverage is unavailable for this ticker."],
            "overall_assessment": "Sentiment risk is unavailable and was excluded from the final score.",
        }
    coverage_status = "VERY_LOW_COVERAGE" if article_count < 3 else "LIMITED_COVERAGE" if article_count < 10 else "ADEQUATE_COVERAGE"
    raw_score = _clamp_score(5.0 - avg_vader * 4.0)
    score, coverage_status = _coverage_adjusted_score(raw_score, article_count)
    evidence = [
        f"FinBERT sentiment unavailable; VADER silver baseline used for {ticker}.",
        f"VADER average sentiment is {avg_vader:.3f} across {article_count} articles.",
    ]
    if _SENTIMENT_FINBERT_LAST_ERROR:
        evidence.append(_SENTIMENT_FINBERT_LAST_ERROR)
    return {
        "agent": "Sentiment Agent",
        "ticker": ticker,
        "company": company_name or ticker,
        "risk_score": score,
        "risk_label": _label_from_score(score),
        "confidence": _coverage_confidence(0.45, article_count),
        "claim_type": "VADER_BASELINE_FALLBACK",
        "model_name": "VADER baseline; ProsusAI/finbert unavailable",
        "metrics": {
            "article_count": article_count,
            "coverage_status": coverage_status,
            "vader_sentiment_mean": round(avg_vader, 4),
            "finbert_positive": 0,
            "finbert_neutral": 0,
            "finbert_negative": 0,
            "avg_finbert_sentiment": None,
            "raw_risk_score": raw_score,
            "coverage_status": coverage_status,
        },
        "evidence": evidence,
        "positive_signals": ["VADER sentiment baseline is non-negative."] if avg_vader >= 0 else [],
        "negative_signals": ["VADER sentiment baseline is negative."] if avg_vader < 0 else [],
        "overall_assessment": f"Sentiment risk is {_label_from_score(score)} after coverage adjustment using VADER fallback sentiment.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the dedicated FinBERT news sentiment agent.")
    parser.add_argument("ticker", help="Ticker symbol to score, for example AAPL.")
    parser.add_argument("--company", default=None, help="Optional company name for report output.")
    parser.add_argument("--as-of", default=None, help="Only use headlines published on or before this date (YYYY-MM-DD).")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output.")
    args = parser.parse_args()

    result = run_sentiment_agent(args.ticker, company_name=args.company, as_of=args.as_of)
    indent = 2 if args.pretty else None
    print(json.dumps(result, indent=indent, sort_keys=bool(indent)))


if __name__ == "__main__":
    main()
