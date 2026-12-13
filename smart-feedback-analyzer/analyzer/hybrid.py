"""Public entry point: FeedbackAnalyzer.

Modes
  rule   - offline lexicon engine only (free, instant, explainable)
  llm    - every review goes to the LLM (best on hard cases, costs money, slower)
  hybrid - rule engine first; only UNCERTAIN reviews go to the LLM:
           low confidence, suspected sarcasm, no evidence, or a language the lexicon barely covers.
           Typically most reviews are decided offline, so cost and latency stay low.
If the LLM fails (no key, network, bad JSON) we fall back to the rule result and say so.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable

from .llm_engine import LLMEngine, LLMError, available_provider
from .rule_engine import RuleConfig, analyze_rule

MODES = ("hybrid", "rule", "llm")


class FeedbackAnalyzer:
    def __init__(self, mode: str = "hybrid", threshold: float = 0.65,
                 rule_config: RuleConfig | None = None, llm: LLMEngine | None = None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        self.threshold = threshold
        self.rule_config = rule_config or RuleConfig()
        self.llm = llm
        self.llm_error: str | None = None
        if self.llm is None and mode != "rule":
            try:
                self.llm = LLMEngine()
            except LLMError as e:
                self.llm_error = str(e)
        self._cache: dict[str, dict] = {}

    @property
    def llm_available(self) -> bool:
        return self.llm is not None

    def needs_llm(self, rule_result: dict) -> str | None:
        """Return the reason to escalate to the LLM, or None."""
        if rule_result["sarcasm"]:
            return "sarcasm suspected"
        if rule_result["confidence"] < self.threshold:
            return f"low confidence ({rule_result['confidence']})"
        if not rule_result["explanation"]["evidence"]:
            return "no sentiment evidence"
        if rule_result["language"] in ("ru", "unknown"):
            return f"language={rule_result['language']}"
        return None

    def analyze(self, text: str) -> dict:
        text = str(text).strip()
        if not text:
            raise ValueError("empty review")
        if text in self._cache:
            return self._cache[text]
        rule = analyze_rule(text, self.rule_config)
        result = rule
        if self.mode != "rule":
            reason = "mode=llm" if self.mode == "llm" else self.needs_llm(rule)
            if reason:
                if self.llm is None:
                    rule["engine"] = "rule (LLM unavailable)"
                else:
                    try:
                        result = self.llm.analyze(text)
                        result["escalation_reason"] = reason
                        result["rule_prediction"] = {k: rule[k] for k in ("sentiment", "topics", "confidence", "sarcasm")}
                        # if the LLM found no topic, keep the lexicon's topics
                        if not result["topics"]:
                            result["topics"] = rule["topics"]
                    except LLMError as e:
                        rule["engine"] = "rule (LLM error)"
                        rule["llm_error"] = str(e)[:200]
                        result = rule
        self._cache[text] = result
        return result

    def analyze_batch(self, texts: Iterable[str], progress: Callable[[int, int], None] | None = None,
                      workers: int = 4) -> list[dict]:
        texts = [str(t).strip() for t in texts if str(t).strip() and str(t).lower() != "nan"]
        n = len(texts)
        out: list[dict | None] = [None] * n
        done = 0
        with ThreadPoolExecutor(max_workers=workers if self.mode != "rule" else 1) as pool:
            for i, res in zip(range(n), pool.map(self.analyze, texts)):
                out[i] = res
                done += 1
                if progress:
                    progress(done, n)
        return [r for r in out if r is not None]


def public_json(result: dict, include_explanation: bool = False) -> dict:
    """The JSON shape from the task (+ a few useful extra fields)."""
    keys = ["text", "sentiment", "topics", "confidence", "aspects", "sarcasm", "language", "engine"]
    out = {k: result.get(k) for k in keys}
    if include_explanation:
        out["explanation"] = result.get("explanation")
    return out


__all__ = ["FeedbackAnalyzer", "public_json", "available_provider", "MODES"]
