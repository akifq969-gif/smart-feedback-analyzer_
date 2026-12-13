"""REST API:  uvicorn api:app --reload   ->  http://localhost:8000/docs"""
from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field

from analyzer import FeedbackAnalyzer, compute_stats, public_json, read_reviews_csv
from analyzer.llm_engine import available_provider

app = FastAPI(title="Smart Feedback Analyzer API", version="1.0.0",
              description="Sentiment + topic analysis of customer reviews (az / en / ru).")
_analyzers: dict[str, FeedbackAnalyzer] = {}
Mode = Literal["hybrid", "rule", "llm"]


def get(mode: str) -> FeedbackAnalyzer:
    if mode not in _analyzers:
        _analyzers[mode] = FeedbackAnalyzer(mode=mode)
    a = _analyzers[mode]
    if mode == "llm" and not a.llm_available:
        raise HTTPException(503, f"LLM not available: {a.llm_error}")
    return a


class ReviewIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000,
                      examples=["Çatdırılma çox gecikdi, amma məhsul keyfiyyətlidir."])
    mode: Mode = "hybrid"
    explain: bool = False


class BatchIn(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=2000)
    mode: Mode = "hybrid"


@app.get("/health")
def health():
    return {"status": "ok", "llm_provider": available_provider()}


@app.post("/analyze")
def analyze(body: ReviewIn):
    try:
        return public_json(get(body.mode).analyze(body.text), include_explanation=body.explain)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.post("/analyze/batch")
def analyze_batch(body: BatchIn):
    results = get(body.mode).analyze_batch(body.texts)
    return {"stats": compute_stats(results), "results": [public_json(r) for r in results]}


@app.post("/analyze/csv")
async def analyze_csv(file: UploadFile, mode: Mode = "hybrid"):
    try:
        texts, col = read_reviews_csv(await file.read())
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    results = get(mode).analyze_batch(texts)
    return {"text_column": col, "stats": compute_stats(results), "results": [public_json(r) for r in results]}
