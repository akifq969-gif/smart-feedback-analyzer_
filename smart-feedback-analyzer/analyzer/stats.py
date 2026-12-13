"""Aggregate statistics and CSV loading for batch analysis."""
from __future__ import annotations

import io
from collections import Counter

import pandas as pd

from .lexicon import TOPICS

SENTIMENTS = ("positive", "neutral", "negative")
TEXT_COLUMN_CANDIDATES = ("text", "review", "rəy", "rey", "comment", "feedback", "mətn", "metn",
                          "content", "message", "şərh", "serh")


def compute_stats(results: list[dict]) -> dict:
    n = len(results)
    if n == 0:
        return {"total": 0}
    s_counts = Counter(r["sentiment"] for r in results)
    t_counts = Counter(t for r in results for t in r["topics"])
    topic_sentiment = {t: {s: 0 for s in SENTIMENTS} for t in TOPICS}
    for r in results:
        for t in r["topics"]:
            # aspect sentiment if known, otherwise the overall review sentiment
            topic_sentiment[t][r.get("aspects", {}).get(t, r["sentiment"])] += 1
    top_topic, top_count = (t_counts.most_common(1)[0] if t_counts else (None, 0))
    return {
        "total": n,
        "sentiment_counts": {s: s_counts.get(s, 0) for s in SENTIMENTS},
        "sentiment_pct": {s: round(100 * s_counts.get(s, 0) / n, 1) for s in SENTIMENTS},
        "topic_counts": {t: t_counts.get(t, 0) for t in TOPICS},
        "top_topic": top_topic,
        "top_topic_count": top_count,
        "no_topic": sum(1 for r in results if not r["topics"]),
        "topic_sentiment": topic_sentiment,
        "avg_confidence": round(sum(r["confidence"] for r in results) / n, 3),
        "low_confidence": sum(1 for r in results if r["confidence"] < 0.65),
        "sarcasm_count": sum(1 for r in results if r.get("sarcasm")),
        "engines": dict(Counter(r.get("engine", "?").split(" (")[0] for r in results)),
    }


def find_text_column(df: pd.DataFrame) -> str:
    lower = {str(c).strip().lower(): c for c in df.columns}
    for cand in TEXT_COLUMN_CANDIDATES:
        if cand in lower:
            return lower[cand]
    obj = [c for c in df.columns if df[c].dtype == object]
    if not obj:
        raise ValueError("CSV-də mətn sütunu tapılmadı")
    return max(obj, key=lambda c: df[c].astype(str).str.len().mean())


def read_reviews_csv(data: bytes | str) -> tuple[list[str], str]:
    """Read reviews from CSV bytes; tolerant to delimiter and encoding. Returns (texts, column)."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "cp1254", "cp1251", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(data), sep=None, engine="python", encoding=enc)
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
    else:
        raise ValueError(f"CSV oxunmadı: {last_err}")
    col = find_text_column(df)
    texts = [str(t).strip() for t in df[col].dropna().tolist() if str(t).strip()]
    return texts, str(col)


def parse_text_list(raw: str) -> list[str]:
    """One review per line (empty lines ignored, leading '-' / '1.' bullets removed)."""
    import re
    lines = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", ln).strip() for ln in raw.splitlines()]
    return [ln for ln in lines if ln]
