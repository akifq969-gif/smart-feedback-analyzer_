"""Unit tests: python -m pytest -q"""
import json

import pytest

from analyzer import FeedbackAnalyzer, analyze_rule, compute_stats, parse_text_list, read_reviews_csv
from analyzer.llm_engine import LLMError, parse_llm_json
from analyzer.preprocess import detect_language, fold, segment


def test_task_example_is_neutral_with_two_topics():
    r = analyze_rule("Çatdırılma çox gecikdi, amma məhsul keyfiyyətlidir.")
    assert r["sentiment"] == "neutral"
    assert r["topics"] == ["delivery", "quality"]
    assert r["aspects"] == {"delivery": "negative", "quality": "positive"}
    assert 0 <= r["confidence"] <= 1


def test_task_sarcasm_example():
    r = analyze_rule("Əla, sifarişim cəmi 3 həftəyə gəldi.")
    assert r["sentiment"] == "negative" and r["sarcasm"] is True
    assert r["confidence"] <= 0.65          # irony stays reviewable


def test_sincere_praise_is_not_sarcasm():
    r = analyze_rule("Əla, sifarişim cəmi 1 günə gəldi.")
    assert r["sentiment"] == "positive" and r["sarcasm"] is False


@pytest.mark.parametrize("text,expected", [
    ("Keyfiyyət yaxşı deyil.", "negative"),        # postposed negation
    ("Bəyənmədim.", "negative"),                   # suffix negation -mə-
    ("Bəyəndim.", "positive"),
    ("not good at all", "negative"),               # English pre-negation
    ("Problemsiz işləyir.", "positive"),           # longest stem beats 'problem'
])
def test_negation(text, expected):
    assert analyze_rule(text)["sentiment"] == expected


def test_no_diacritics_matches_same_as_diacritics():
    a = analyze_rule("Çatdırılma sürətli idi, məhsul əla.")
    b = analyze_rule("Catdirilma suretli idi, mehsul ela.")
    assert (a["sentiment"], a["topics"]) == (b["sentiment"], b["topics"])


def test_azerbaijani_lowercase_and_fold():
    assert fold("İLK QIRMIZI Şəkil") == "ilk qirmizi sekil"


def test_language_detection():
    assert detect_language("Məhsul əladır") == "az"
    assert detect_language("Great quality and fast shipping") == "en"
    assert detect_language("Доставка быстрая") == "ru"


def test_segmentation_on_contrast_word():
    segs = segment("Qiymət bahadır amma keyfiyyət yaxşıdır")
    assert len(segs) == 2 and segs[1].after_contrast


def test_refund_is_service_not_price():
    assert analyze_rule("Pulumu geri qaytarmırlar.")["topics"] == ["service"]


def test_stats():
    rs = [analyze_rule(t) for t in ["Məhsul əladır", "Çatdırılma gecikdi", "Sifariş dünən çatdı"]]
    s = compute_stats(rs)
    assert s["total"] == 3
    assert sum(s["sentiment_counts"].values()) == 3
    assert abs(sum(s["sentiment_pct"].values()) - 100) < 0.2
    assert s["top_topic"] == "delivery" and s["top_topic_count"] == 2


def test_csv_reader_finds_text_column():
    texts, col = read_reviews_csv("id;rəy\n1;Məhsul əladır\n2;Pis xidmət\n")
    assert col == "rəy" and texts == ["Məhsul əladır", "Pis xidmət"]


def test_parse_text_list():
    assert parse_text_list("- bir\n\n2. iki\n üç ") == ["bir", "iki", "üç"]


def test_llm_json_parsing_and_validation():
    raw = 'Sure: {"sentiment":"Negative","topics":["delivery","colour"],"aspects":{"delivery":"negative"},' \
          '"sarcasm":true,"confidence":1.7,"rationale":"x"}'
    r = parse_llm_json(raw, "t")
    assert r["sentiment"] == "negative" and r["topics"] == ["delivery"] and r["confidence"] == 1.0
    with pytest.raises(LLMError):
        parse_llm_json('{"sentiment":"angry"}', "t")


class _FakeLLM:
    name = "fake"

    def __init__(self):
        self.calls = 0

    def analyze(self, text):
        self.calls += 1
        r = parse_llm_json(json.dumps({"sentiment": "negative", "topics": ["delivery"], "confidence": 0.9}), text)
        r["engine"] = "llm (fake)"
        return r


def test_hybrid_only_escalates_uncertain_reviews():
    llm = _FakeLLM()
    a = FeedbackAnalyzer(mode="hybrid", llm=llm)
    assert a.analyze("Məhsul çox keyfiyyətlidir, hər kəsə tövsiyə edirəm!")["engine"] == "rule"
    r = a.analyze("Əla, sifarişim cəmi 3 həftəyə gəldi.")         # sarcasm -> LLM
    assert r["engine"].startswith("llm") and r["escalation_reason"] == "sarcasm suspected"
    assert llm.calls == 1


def test_hybrid_without_key_falls_back_to_rules(monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "LLM_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    a = FeedbackAnalyzer(mode="hybrid")
    r = a.analyze("Sifariş dünən çatdı.")
    assert r["engine"] == "rule (LLM unavailable)" and r["sentiment"] == "neutral"


def test_empty_review_rejected():
    with pytest.raises(ValueError):
        FeedbackAnalyzer(mode="rule").analyze("   ")
