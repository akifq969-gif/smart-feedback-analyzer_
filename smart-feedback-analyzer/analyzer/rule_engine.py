"""Offline, explainable rule-based engine (no API key, no internet, ~0.1 ms per review).

Pipeline for one review:
  1. segment()            -> clauses split on punctuation and contrast words
  2. lexicon matching     -> phrases first, then exact words, then stems (prefixes)
  3. modifiers            -> intensifiers ('çox'), diminishers ('bir az'), negation
                             (az: 'yaxşı deyil' - negator AFTER the word;
                              en/ru: 'not good' - negator BEFORE the word;
                              suffix: 'bəyənmədim')
  4. duration cue         -> '3 həftəyə gəldi' = slow delivery (negative),
                             '1 günə gəldi' = fast delivery (positive)
  5. sarcasm heuristics   -> praise + a clearly bad fact => flip praise to negative
  6. scoring              -> mixed reviews (neither side > 2x the other) are NEUTRAL,
                             the same convention as in the task example
  7. aspects              -> sentiment per topic, computed per clause
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from . import lexicon as L
from .preprocess import Segment, detect_language, fold, normalize, segment

_NUM_WORDS = {"bir": 1, "iki": 2, "uc": 3, "dord": 4, "bes": 5, "alti": 6, "yeddi": 7, "sekkiz": 8,
              "doqquz": 9, "on": 10, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
_DURATION = re.compile(
    r"\b(?P<ex>cemi |yalniz |only |just |sadece )?(?P<n>\d+|" + "|".join(_NUM_WORDS) + r")\s*"
    r"(?P<u>saat|gun|hefte|ay|hour|day|week|month)\w*")
_DELIVERY_CTX = ("gel", "catd", "catm", "gozle", "arriv", "deliver", "took", "сифар")
_QUALITY_WORDS = ("keyfiyyet", "material", "quality")

_PREFIX_POS = sorted(L.POS_PREFIX.items(), key=lambda kv: -len(kv[0]))
_PREFIX_NEG = sorted(L.NEG_PREFIX.items(), key=lambda kv: -len(kv[0]))


@dataclass
class RuleConfig:
    """Switches used for the ablation study in evaluate.py."""
    use_negation: bool = True
    use_modifiers: bool = True
    use_duration_cue: bool = True
    use_sarcasm: bool = True
    use_mixed_rule: bool = True
    mixed_ratio: float = 2.0          # polar only if one side is MORE than 2x the other


@dataclass
class Hit:
    term: str
    weight: float
    seg: int
    pos: int                    # token index inside the segment
    kind: str = "lexicon"       # lexicon | phrase | negator | duration
    notes: list[str] = field(default_factory=list)


def _lookup(tok: str) -> float:
    if tok in L.POS_EXACT:
        return L.POS_EXACT[tok]
    if tok in L.NEG_EXACT:
        return -L.NEG_EXACT[tok]
    # the LONGEST matching stem wins: 'problemsiz' (+) beats 'problem' (-)
    best_len, best_w = 0, 0.0
    for stem, w in _PREFIX_NEG:
        if len(stem) > best_len and tok.startswith(stem):
            best_len, best_w = len(stem), -w
    for stem, w in _PREFIX_POS:
        if len(stem) > best_len and tok.startswith(stem):
            best_len, best_w = len(stem), w
    return best_w


def _has_verb_negation(tok: str) -> bool:
    """'bəyənmədim' -> True, 'bəyəndim' -> False."""
    for stem in L.VERB_STEMS:
        if tok.startswith(stem):
            rest = tok[len(stem):]
            return len(rest) >= 2 and rest[0] == "m" and rest[1] in "aeiu"
    return False


def _az_negator(tok: str) -> float | None:
    if tok in L.AZ_NEGATORS_EXACT:
        return L.AZ_NEGATORS_EXACT[tok]
    for stem, own in L.AZ_NEGATORS_PREFIX.items():
        if tok.startswith(stem):
            return own
    return None


def _flip(w: float) -> float:
    # "yaxşı deyil" is clearly negative; "pis deyil" (not bad) is only mildly positive.
    return -w * 0.9 if w > 0 else -w * 0.5


def _match_phrase(tokens: list[str], i: int, table: dict) -> tuple[int, object] | None:
    for phrase in sorted((p for p in table if p[0] == tokens[i]), key=len, reverse=True):
        if tuple(tokens[i:i + len(phrase)]) == phrase:
            return len(phrase), table[phrase]
    return None


def _segment_hits(seg: Segment, si: int, cfg: RuleConfig, cues: set[str]) -> list[Hit]:
    toks, hits = seg.tokens, []
    mult, mult_ttl, pre_neg_ttl = 1.0, 0, 0
    i = 0
    while i < len(toks):
        tok = toks[i]
        # -- multi-word expressions
        ph = _match_phrase(toks, i, L.PHRASES)
        if ph:
            n, (w, flag) = ph
            if flag:
                cues.add(flag)
            if w:
                w = w * (mult if mult_ttl > 0 else 1.0)
                hits.append(Hit(" ".join(toks[i:i + n]), w, si, i, "phrase"))
            i += n
            mult_ttl = 0
            continue
        dim = _match_phrase(toks, i, L.DIMINISHERS_PHRASES)
        if dim and cfg.use_modifiers:
            n, m = dim
            mult, mult_ttl = m, 3
            i += n
            continue
        # -- modifiers
        if cfg.use_modifiers and tok in L.INTENSIFIERS:
            mult, mult_ttl = L.INTENSIFIERS[tok], 3
            i += 1
            continue
        if cfg.use_modifiers and tok in L.DIMINISHERS:
            mult, mult_ttl = L.DIMINISHERS[tok], 3
            i += 1
            continue
        if cfg.use_negation and tok in L.PRE_NEGATORS:
            pre_neg_ttl = L.NEG_WINDOW + 1
            i += 1
            continue
        own = _az_negator(tok) if cfg.use_negation else None
        if own is not None:
            target = next((h for h in reversed(hits)
                           if i - h.pos <= L.NEG_WINDOW and "negated" not in h.notes), None)
            if target is not None:
                target.weight = _flip(target.weight)
                target.notes.append("negated")
                target.term += f" {tok}"
            elif own:
                hits.append(Hit(tok, own, si, i, "negator"))
            i += 1
            continue
        # -- plain lexicon word
        w = _lookup(tok)
        if w:
            h = Hit(tok, w, si, i)
            if mult_ttl > 0:
                h.weight *= mult
                h.notes.append(f"x{mult}")
            if cfg.use_negation and (pre_neg_ttl > 0 or _has_verb_negation(tok)):
                h.weight = _flip(h.weight)
                h.notes.append("negated")
            hits.append(h)
            mult_ttl = 0
        mult_ttl = max(0, mult_ttl - 1)
        pre_neg_ttl = max(0, pre_neg_ttl - 1)
        i += 1

    # 'ucuz' about quality means cheap = low quality ("keyfiyyəti ucuzdur", "ucuz material")
    if any(t.startswith(_QUALITY_WORDS) for t in toks):
        for h in hits:
            if h.term.startswith(("ucuz", "cheap")) and h.weight > 0:
                h.weight = -1.0
                h.notes.append("cheap-quality")

    # delivery duration: long wait = negative, very fast = positive
    if cfg.use_duration_cue:
        text = " ".join(toks)
        if any(t.startswith(_DELIVERY_CTX) for t in toks):
            for m in _DURATION.finditer(text):
                n = int(m["n"]) if m["n"].isdigit() else _NUM_WORDS[m["n"]]
                u = m["u"]
                long_wait = (u in ("hefte", "week") and n >= 2) or (u in ("ay", "month")) or \
                            (u in ("gun", "day") and n >= 7)
                fast = u in ("saat", "hour") or (u in ("gun", "day") and n <= 2)
                if long_wait:
                    hits.append(Hit(m.group(0).strip(), -1.0, si, len(toks), "duration"))
                    if m["ex"]:
                        cues.add("exaggeration")
                elif fast:
                    hits.append(Hit(m.group(0).strip(), 0.8, si, len(toks), "duration"))
    return hits


def _segment_topics(seg: Segment) -> list[str]:
    found: list[str] = []
    for j, tok in enumerate(seg.tokens):
        if tok.startswith("pul") and any(t.startswith(L.REFUND_WORDS) for t in seg.tokens[j + 1:j + 4]):
            if "service" not in found:
                found.append("service")
            continue  # refund request: service, not price
        for topic in L.TOPICS:
            if topic in found:
                continue
            if tok.startswith(L.TOPIC_PREFIX[topic]) or tok in L.TOPIC_EXACT.get(topic, ()):
                found.append(topic)
        if "delivery" not in found and tok.startswith(L.DELIVERY_VERBS):
            if j == 0 or seg.tokens[j - 1] not in L.DELIVERY_VERB_BLOCKERS:
                found.append("delivery")
    return found


def _detect_sarcasm(raw: str, segs: list[Segment], hits: list[Hit], cues: set[str]) -> list[str]:
    reasons = []
    pos = [h for h in hits if h.weight > 0]
    neg = [h for h in hits if h.weight < 0]
    if "sarcasm_cue" in cues and neg:
        reasons.append("ironic phrase ('nə yaxşı ki') + complaint")
    if "exaggeration" in cues:
        reasons.append("'cəmi/yalnız' + very long wait")
    if pos and any(c in L.SARCASM_EMOJI for c in raw):
        reasons.append("eye-roll emoji with praise")
    for q in re.findall(r'"([^"]{1,25})"', raw):
        if any(_lookup(t) > 0 for t in fold(q).split()):
            reasons.append("praise in scare quotes")
    # praise-only opening ("Əla," / "Möhtəşəm xidmət!") followed by a complaint, no 'amma'
    if segs and pos and neg and not any(s.after_contrast for s in segs):
        lead = segs[0]
        lead_pos = [h for h in hits if h.seg == 0 and h.weight > 0]
        lead_neg = [h for h in hits if h.seg == 0 and h.weight < 0]
        short_exclaim = len(lead.tokens) == 1 and lead.tokens[0] in L.INTERJECTIONS or \
            ("!" in lead.end and len(lead.tokens) <= 3)
        rest_neg = [h for h in neg if h.seg > 0]
        if lead_pos and not lead_neg and short_exclaim and rest_neg:
            reasons.append("praise-only opening followed by a complaint")
    return reasons


def _confidence(pos: float, neg: float, label: str, cfg: RuleConfig) -> float:
    total = pos + neg
    if total == 0:
        return 0.55                       # no evidence at all: low confidence -> LLM in hybrid mode
    dominance = abs(pos - neg) / total    # 0 = perfectly mixed, 1 = one-sided
    strength = 1 - math.exp(-total / 1.5) # more evidence -> more confident
    if label == "neutral":
        threshold = (cfg.mixed_ratio - 1) / (cfg.mixed_ratio + 1)
        return round(0.6 + 0.25 * max(0.0, 1 - dominance / threshold) * strength, 2)
    return round(min(0.97, 0.55 + 0.4 * dominance * strength), 2)


def analyze_rule(text: str, cfg: RuleConfig | None = None) -> dict:
    cfg = cfg or RuleConfig()
    raw = normalize(text)
    segs = segment(raw)
    cues: set[str] = set()
    hits: list[Hit] = []
    for si, seg in enumerate(segs):
        hits.extend(_segment_hits(seg, si, cfg, cues))

    sarcasm_reasons = _detect_sarcasm(raw, segs, hits, cues) if cfg.use_sarcasm else []
    if sarcasm_reasons:
        for h in hits:
            if h.weight > 0:
                h.weight = -abs(h.weight)
                h.notes.append("ironic")

    pos = sum(h.weight for h in hits if h.weight > 0)
    neg = -sum(h.weight for h in hits if h.weight < 0)
    if pos == neg == 0:
        label = "neutral"
    elif cfg.use_mixed_rule and pos and neg and max(pos, neg) <= cfg.mixed_ratio * min(pos, neg):
        label = "neutral"                 # genuinely mixed review
    else:
        label = "positive" if pos > neg else "negative" if neg > pos else "neutral"
    conf = _confidence(pos, neg, label, cfg)
    if sarcasm_reasons:
        conf = min(conf, 0.65)            # irony is hard: keep it reviewable

    # topics + aspect-level sentiment
    seg_topics = [_segment_topics(s) for s in segs]
    for i, s in enumerate(segs):
        judged = any(h.seg == i and h.kind in ("lexicon", "phrase") for h in hits)
        if judged and "quality" not in seg_topics[i] and any(t.startswith(L.PRODUCT_WORDS) for t in s.tokens):
            seg_topics[i].append("quality")
    seg_scores = [sum(h.weight for h in hits if h.seg == i) for i in range(len(segs))]
    aspect_score: dict[str, float] = {}
    order: list[str] = []
    for i, tops in enumerate(seg_topics):
        for t in tops:
            if t not in order:
                order.append(t)
            aspect_score[t] = aspect_score.get(t, 0.0) + seg_scores[i]
    # clause with sentiment but no topic ("Əla,") -> attach to the nearest clause with a topic
    for i, tops in enumerate(seg_topics):
        if not tops and seg_scores[i]:
            neighbours = [j for j in (i - 1, i + 1) if 0 <= j < len(segs) and seg_topics[j]]
            for t in (seg_topics[neighbours[0]] if neighbours else []):
                aspect_score[t] += seg_scores[i]
    aspects = {t: ("positive" if s > 0.25 else "negative" if s < -0.25 else "neutral")
               for t, s in ((t, aspect_score[t]) for t in order)}

    return {
        "text": text,
        "sentiment": label,
        "topics": order,
        "confidence": conf,
        "aspects": aspects,
        "sarcasm": bool(sarcasm_reasons),
        "language": detect_language(raw),
        "engine": "rule",
        "explanation": {
            "positive_score": round(pos, 2),
            "negative_score": round(neg, 2),
            "evidence": [{"term": h.term, "weight": round(h.weight, 2), "notes": h.notes} for h in hits],
            "sarcasm_reasons": sarcasm_reasons,
        },
    }
