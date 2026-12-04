"""Shared append-only storage for Bronze news headlines."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


BRONZE_COLUMNS = [
    "ticker", "company", "published_at", "title", "description",
    "source", "author", "url",
]


def _title_key(title: pd.Series) -> pd.Series:
    return title.str.lower().map(lambda value: re.sub(r"[^a-z0-9]+", " ", value).strip())


def normalize_news_rows(rows: Iterable[dict[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    frame = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    if frame.empty:
        return pd.DataFrame(columns=BRONZE_COLUMNS)
    # Old pandas index columns ("Unnamed: 0") carry no information.
    frame = frame.loc[:, [c for c in frame.columns if not str(c).startswith("Unnamed")]]
    for column in BRONZE_COLUMNS:
        if column not in frame.columns:
            frame[column] = ""
    frame["ticker"] = frame["ticker"].fillna("").astype(str).str.upper().str.strip()
    frame["title"] = frame["title"].fillna("").astype(str).str.strip()
    frame["url"] = frame["url"].fillna("").astype(str).str.strip()
    frame["published_at"] = pd.to_datetime(
        frame["published_at"], format="mixed", utc=True, errors="coerce"
    ).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    frame = frame.dropna(subset=["published_at"])
    return frame[BRONZE_COLUMNS + [c for c in frame.columns if c not in BRONZE_COLUMNS]]


def dedupe_news(frame: pd.DataFrame) -> pd.DataFrame:
    """Dedup per ticker: by URL, then by normalized title.

    The same article can legitimately belong to several tickers, so URL
    duplicates are only removed within one ticker.
    """
    with_url = frame[frame["url"] != ""].drop_duplicates(subset=["ticker", "url"], keep="last")
    without_url = frame[frame["url"] == ""]
    frame = pd.concat([with_url, without_url], ignore_index=True)
    key = _title_key(frame["title"])
    titled = key != ""
    keep = ~(titled & frame.assign(_k=key).duplicated(subset=["ticker", "_k"], keep="last"))
    return frame[keep]


def merge_news_rows(path: str | Path, rows: Iterable[dict[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    """Merge rows without deleting existing records; replace the file atomically."""
    target = Path(path)
    existing = pd.read_csv(target) if target.exists() else pd.DataFrame(columns=BRONZE_COLUMNS)
    incoming = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    combined = normalize_news_rows(pd.concat([existing, incoming], ignore_index=True))
    if combined.empty:
        return combined
    combined = dedupe_news(combined)
    combined = combined.sort_values(["ticker", "published_at", "title"]).reset_index(drop=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent, text=True)
    os.close(fd)
    temp = Path(temp_name)
    try:
        combined.to_csv(temp, index=False)
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)
    return combined
