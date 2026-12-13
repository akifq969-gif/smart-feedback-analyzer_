"""Hand-written sentiment and topic lexicon (Azerbaijani + English + a little Russian).

Every entry is in *folded* form (see preprocess.fold): 'keyfiyyətli' -> 'keyfiyyetli'.
Azerbaijani is agglutinative ('gecik' -> 'gecikdi', 'gecikmə', 'gecikib'), so most entries are
STEMS matched as token prefixes. Short or ambiguous words are matched EXACTLY
(e.g. 'ela' must not match 'elave' = 'əlavə', 'additional').
"""
from __future__ import annotations

# ---------------------------------------------------------------- sentiment (weight > 0 positive)
POS_EXACT = {
    "ela": 1.0, "eladir": 1.0, "eladi": 1.0, "tez": 0.4, "pulsuz": 0.5, "ideal": 1.0,
    # en
    "good": 1.0, "great": 1.0, "nice": 0.8, "love": 1.2, "loved": 1.2, "fast": 0.8, "quick": 0.8,
    "best": 1.2, "perfect": 1.2, "happy": 0.8, "awesome": 1.2, "cheap": 0.5, "polite": 1.0,
    # ru
    "отлично": 1.0, "хорошо": 1.0, "супер": 1.0,
}
POS_PREFIX = {
    "yaxsi": 1.0, "keyfiyyetli": 1.0, "mukemmel": 1.2, "mohtesem": 1.2, "super": 1.0,
    "beyen": 1.0, "tovsiye": 1.0, "mennun": 1.0, "razi": 0.8, "tesekkur": 0.8, "suretli": 1.0,
    "vaxtinda": 1.0, "nezaketli": 1.0, "mehriban": 1.0, "gozel": 1.0, "qeseng": 1.0,
    "rahat": 0.6, "serfeli": 1.0, "munasib": 0.6, "ucuz": 0.5, "salamat": 0.6, "orijinal": 0.6,
    "davamli": 0.8, "sevdi": 1.0, "sevir": 1.0, "sevin": 1.0, "heyran": 1.0, "qaydasinda": 0.6,
    "excellent": 1.2, "amazing": 1.2, "recommend": 1.0, "friendly": 1.0, "helpful": 1.0,
    "satisf": 0.8, "worth": 0.8, "deyer": 1.0, "problemsiz": 1.0, "isleyir": 0.5,
    "sebirle": 0.6, "seliqeli": 0.8,
    "отличн": 1.0, "хорош": 1.0, "быстр": 0.8, "рекоменд": 1.0, "дешев": 0.5, "вежлив": 1.0,
}
NEG_EXACT = {
    "pis": 1.0, "pisdir": 1.0, "gec": 1.0, "bad": 1.0, "late": 1.0, "slow": 0.8, "worst": 1.3,
    "poor": 1.0, "fake": 1.3, "rude": 1.2, "broken": 1.2, "awful": 1.3, "terrible": 1.3,
    "плохо": 1.0, "ужасно": 1.3,
}
NEG_PREFIX = {
    "berbad": 1.3, "gecik": 1.0, "xarab": 1.2, "siniq": 1.2, "sindi": 1.2, "sinib": 1.2,
    "qiriq": 1.2, "qirildi": 1.2, "baha": 1.0, "kobud": 1.2, "narazi": 1.0, "zeif": 1.0,
    "keyfiyyetsiz": 1.3, "saxta": 1.3, "aldat": 1.3, "yalan": 1.0, "problem": 0.7, "sikayet": 0.7,
    "itib": 1.0, "itdi": 1.0, "ezik": 0.8, "ciriq": 1.0, "dagil": 1.0, "iyrenc": 1.3,
    "biabir": 1.3, "deymez": 1.0, "rezil": 1.3, "lekeli": 0.8, "defekt": 1.0, "gozleyir": 0.5,
    "islemir": 1.0, "islemedi": 1.0, "sevmedi": 1.0, "sevmir": 1.0, "qaytarm": 1.0, "yavas": 0.8, "pisdi": 1.0,
    "disappoint": 1.0, "expensive": 1.0, "overpriced": 1.2, "damaged": 1.0, "defective": 1.2,
    "waste": 1.2, "horrible": 1.3, "solgun": 0.8,
    "плох": 1.0, "ужас": 1.3, "дорог": 1.0, "опозд": 1.0, "задерж": 1.0, "сломал": 1.2,
    "груб": 1.2, "брак": 1.2,
}

# Multi-word expressions are matched first and "consume" their tokens.
# value = (weight, flag) ; flag: None | "sarcasm_cue"
PHRASES: dict[tuple[str, ...], tuple[float, str | None]] = {
    ("xosuma", "geldi"): (1.0, None), ("xosum", "geldi"): (1.0, None),
    ("xosuma", "gelmedi"): (-1.0, None),
    ("razi", "qaldim"): (1.0, None), ("razi", "qalmadim"): (-1.0, None),
    ("sag", "olun"): (0.8, None), ("sag", "olsun"): (0.8, None),
    ("hell", "etdi"): (1.0, None), ("hell", "etdiler"): (1.0, None),
    ("problemi", "hell", "etdi"): (1.0, None), ("problemi", "hell", "etdiler"): (1.0, None),
    ("uygun", "gelmir"): (-1.0, None), ("uygun", "gelmedi"): (-1.0, None),
    ("kimi", "deyil"): (-0.8, None),
    ("yuksek", "seviyyede"): (1.0, None), ("yuksek", "seviyyededir"): (1.0, None),
    ("gozlediyimden", "asagidir"): (-1.0, None), ("gozlediyimden", "asagi"): (-1.0, None),
    ("hele", "de"): (-0.5, None),
    ("pul", "atmaq"): (-1.0, None), ("pulun", "deyer"): (1.0, None),
    ("buy", "again"): (0.8, None), ("never", "again"): (-1.2, None),
    ("ne", "yaxsi", "ki"): (0.0, "sarcasm_cue"),     # 'nə yaxşı ki' - often ironic
    ("yeah", "right"): (0.0, "sarcasm_cue"),
}

# ---------------------------------------------------------------- modifiers
INTENSIFIERS = {"cox": 1.5, "lap": 1.5, "olduqca": 1.4, "hec": 1.3, "cidden": 1.3, "tamamile": 1.4,
                "very": 1.5, "really": 1.4, "so": 1.3, "extremely": 1.6, "очень": 1.5}
DIMINISHERS_PHRASES = {("bir", "az"): 0.5, ("a", "bit"): 0.5}
DIMINISHERS = {"biraz": 0.5, "azca": 0.5, "nisbeten": 0.6, "slightly": 0.5, "somewhat": 0.6}

# Azerbaijani negation FOLLOWS the word it negates ("yaxşı deyil", "tövsiyə etmirəm").
# value = own weight used when there is nothing to flip ("cavab vermədi" -> negative).
AZ_NEGATORS_EXACT = {"yox": 0.0, "yoxdur": 0.0}
AZ_NEGATORS_PREFIX = {
    "deyil": -0.3, "etmir": 0.0, "etmer": 0.0, "etmedi": 0.0, "etmemi": 0.0, "olmadi": 0.0,
    "olmur": 0.0, "olmayib": 0.0, "qalmadi": -0.5, "gelmedi": -1.0, "gelmir": -0.8,
    "vermedi": -1.0, "vermir": -0.8, "acmadi": -1.0, "acmir": -0.8,
}
# English / Russian negation PRECEDES the word ("not good", "не понравилось").
PRE_NEGATORS = {"not", "no", "never", "dont", "didnt", "isnt", "wasnt", "doesnt", "wont", "cant", "не", "нет"}
NEG_WINDOW = 3

# Positive verb stems that can carry the negative suffix -ma/-mə inside the same token:
# 'bəyəndim' (liked) vs 'bəyənmədim' (did not like).
VERB_STEMS = ("beyen",)

# Sarcasm helpers
SARCASM_EMOJI = set("🙄🙃😒😑🤡")
INTERJECTIONS = {"ela", "super", "mohtesem", "mukemmel", "tesekkurler", "tesekkur", "great",
                 "perfect", "wonderful", "amazing", "thanks", "отлично", "супер", "спасибо"}
EXAGGERATION_WORDS = {"cemi", "yalniz", "sadece", "only", "just", "всего"}

# ---------------------------------------------------------------- topics
TOPIC_LABELS_AZ = {"price": "Qiymət", "service": "Xidmət", "quality": "Keyfiyyət", "delivery": "Çatdırılma"}
TOPICS = ("price", "service", "quality", "delivery")

TOPIC_PREFIX = {
    "price": ("qiymet", "baha", "ucuz", "pul", "endirim", "manat", "serfeli", "deymez", "deyer",
              "xerc", "kampaniya", "price", "expensive", "cheap", "cost", "money", "discount",
              "overpriced", "worth", "цен", "дорог", "дешев", "скидк"),
    "service": ("xidmet", "operator", "satici", "menecer", "isci", "destek", "zeng", "cavab",
                "nezaket", "kobud", "mehriban", "qaytar", "musteri", "konsultant", "sebir", "hell",
                "service", "support", "staff", "seller", "rude", "helpful", "customer", "refund",
                "polite", "обслуж", "продав", "оператор", "менеджер", "груб", "вежлив"),
    "quality": ("keyfiyyet", "material", "xarab", "siniq", "sindi", "sinib", "qiriq", "qirildi",
                "davamli", "orijinal", "saxta", "defekt", "reng", "olcu", "islemir", "isleyir",
                "islemedi", "dagil", "ciriq", "salamat", "lekeli", "quality", "broken", "defective",
                "material", "durable", "fake", "damaged", "качеств", "брак", "сломал"),
    "delivery": ("catdir", "kuryer", "kurye", "gecik", "vaxtinda", "baglama", "qablasdir", "poct",
                 "kargo", "delivery", "deliver", "shipping", "shipped", "courier", "package",
                 "parcel", "arrived", "достав", "курьер", "посылк", "опозд"),
}
TOPIC_EXACT = {"delivery": {"gec", "late"}}
# 'gəldi' means 'arrived' (delivery) unless it is part of 'xoşuma gəldi' / 'uyğun gəlmir'.
DELIVERY_VERBS = ("geldi", "gelib", "gelecek", "gelmedi", "gelmir", "catdi", "catmadi", "catib")
# "pulumu geri qaytarın" is a refund request -> service, not price.
REFUND_WORDS = ("geri", "qaytar", "back", "refund", "вернит", "возврат")
# A clause that evaluates "the product" itself is about quality ("məhsul əladır").
PRODUCT_WORDS = ("mehsul", "product", "item", "товар")
DELIVERY_VERB_BLOCKERS = {"xosuma", "xosum", "uygun", "agla", "gozume"}
