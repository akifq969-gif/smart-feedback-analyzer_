"""Text preprocessing for Azerbaijani / English / Russian reviews.

Key ideas:
* Azerbaijani-aware lower-casing (I -> ı, İ -> i), which Python's str.lower() gets wrong.
* "Folding" (ə->e, ç->c, ş->s, ğ->g, ı->i, ö->o, ü->u) so that reviews typed on a keyboard
  without Azerbaijani letters ("catdirilma gecikdi") match the same lexicon entries.
* Splitting a review into segments (clauses) on punctuation and contrast words
  (amma, ancaq, lakin, but ...). Segments are used for aspect-level sentiment and sarcasm cues.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

_FOLD = str.maketrans({
    "ə": "e", "ç": "c", "ş": "s", "ğ": "g", "ı": "i", "ö": "o", "ü": "u",
    "â": "a", "î": "i", "û": "u", "ё": "е",
})
_URL = re.compile(r"https?://\S+|www\.\S+")
_WS = re.compile(r"\s+")
_TOKEN = re.compile(r"[a-zа-я0-9]+")
_SEG_DELIM = re.compile(r"([,.!?;:…]+|\n+)")

CONTRAST_WORDS = {
    "amma", "ancaq", "lakin", "ise", "feqet",          # az (folded): amma, ancaq, lakin, isə, fəqət
    "but", "however", "though", "although", "yet",     # en
    "но", "однако", "зато",                            # ru
}

_AZ_CHARS = set("əğıöüçş")
_AZ_WORDS = {"ve", "amma", "cox", "deyil", "idi", "bu", "da", "de", "ki", "mehsul", "sifaris",
             "catdirilma", "qiymet", "xidmet", "keyfiyyet", "ela", "pis", "yaxsi", "gelmedi", "geldi"}
_EN_WORDS = {"the", "and", "is", "was", "it", "very", "not", "but", "with", "my", "this", "of",
             "to", "for", "good", "bad", "great", "late", "fast"}


def normalize(text: str) -> str:
    """Light cleaning that keeps the meaning (and emojis) intact."""
    text = unicodedata.normalize("NFC", str(text))
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = text.replace("«", '"').replace("»", '"')
    text = _URL.sub(" ", text)
    text = re.sub(r"n't\b", " not", text, flags=re.IGNORECASE)
    return _WS.sub(" ", text).strip()


def az_lower(text: str) -> str:
    """Lower-case with Azerbaijani dotted/dotless i rules."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def fold(text: str) -> str:
    """Lower-case and strip Azerbaijani diacritics: 'Çatdırılma' -> 'catdirilma'."""
    return az_lower(text).translate(_FOLD)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(fold(text))


def detect_language(text: str) -> str:
    """Tiny heuristic language id: 'az', 'en', 'ru' or 'unknown'."""
    letters = [c for c in az_lower(text) if c.isalpha()]
    if not letters:
        return "unknown"
    cyr = sum("а" <= c <= "я" or c == "ё" for c in letters)
    if cyr / len(letters) > 0.3:
        return "ru"
    if any(c in _AZ_CHARS for c in letters):
        return "az"
    toks = set(tokenize(text))
    az, en = len(toks & _AZ_WORDS), len(toks & _EN_WORDS)
    if az == en == 0:
        return "unknown"
    return "az" if az >= en else "en"


@dataclass
class Segment:
    tokens: list[str]
    end: str = ""                 # punctuation that closed the segment ("," "!" ...)
    after_contrast: bool = False  # True if the segment starts right after amma/but/...
    offset: int = 0               # index of the first token in the whole review
    text: str = field(default="", repr=False)


def segment(text: str) -> list[Segment]:
    """Split a review into clause-like segments on punctuation and contrast words."""
    parts = _SEG_DELIM.split(fold(normalize(text)))
    segments: list[Segment] = []
    offset = 0
    # parts alternates [chunk, delim, chunk, delim, ...]
    for i in range(0, len(parts), 2):
        chunk = parts[i]
        delim = parts[i + 1].strip() if i + 1 < len(parts) else ""
        toks = _TOKEN.findall(chunk)
        current: list[str] = []
        after_contrast = False
        for tok in toks:
            if tok in CONTRAST_WORDS:
                if current:
                    segments.append(Segment(current, "", after_contrast, offset))
                    offset += len(current)
                current, after_contrast = [], True
                offset += 1  # contrast word itself is consumed
                continue
            current.append(tok)
        if current:
            segments.append(Segment(current, delim, after_contrast, offset))
            offset += len(current)
        elif after_contrast and segments:
            segments[-1].end = delim
    return segments
