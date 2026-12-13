# 💬 Smart Feedback Analyzer

Müştəri rəylərinin **tonunu** (Positive / Neutral / Negative) və **mövzusunu** (qiymət, xidmət, keyfiyyət, çatdırılma) müəyyən edən, ümumi mənzərəni rəqəm və qrafiklərlə göstərən AI aləti.

**NV ProjectLab · AI Engineering qəbul tapşırığı (NVPL-AI-01)**

![Tək rəy analizi](docs/screenshot_single.png)

## Tapşırığın tələbləri: harada yerinə yetirilib

| Tələb | Harada |
|---|---|
| ✓ Rəy mətnini daxil etmək | Streamlit → "Tək rəy", API → `POST /analyze` |
| ✓ Ton: Positive / Neutral / Negative | `sentiment` sahəsi |
| ✓ Mövzu: qiymət, xidmət, keyfiyyət, çatdırılma | `topics` sahəsi (bir rəydə bir neçə mövzu ola bilər) |
| ✓ Toplu analiz (CSV və ya siyahı) | "Toplu analiz": CSV yükləmə, siyahı yapışdırma, demo dataset; API → `/analyze/batch`, `/analyze/csv` |
| ✓ Ümumi statistika | Ton faizləri, mövzu sayları, ən çox qeyd olunan mövzu, orta etibarlılıq |
| ✓ Nəticə interfeysdə və ya JSON-da | Hər ikisində. JSON və CSV kimi yükləmək də olur |
| + Azərbaycan dili dəstəyi | Azərbaycan dili üçün lüğət, `I/ı` qaydası, diakritiksiz yazı (`catdirilma`), inkar şəkilçiləri. Əlavə olaraq ingilis və rus dili |
| + Confidence score | `confidence` sahəsi (0–1) və interfeysdə göstərici |
| + Qrafiklər | Ton donut qrafiki, "mövzu × ton" qrafiki, confusion matrix |
| + Demo | 50 rəylik demo dataset (`data/sample_reviews.csv`), hazır nümunələr |
| Əlavə | Aspekt səviyyəsində ton (`aspects`), sarkazm aşkarlanması, izah olunan qərarlar, FastAPI, 20 unit test |

## Sürətli başlanğıc

```bash
git clone <repo-url> && cd smart-feedback-analyzer
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py              # interfeys  → http://localhost:8501
uvicorn api:app --reload          # REST API   → http://localhost:8000/docs
python evaluate.py                # dəqiqlik testi → results/
python -m pytest -q               # unit testlər
```

**API açarı məcburi deyil.** Açar olmadan alət tam offline işləyir (lüğət mühərriki). LLM-i qoşmaq üçün:

```bash
cp .env.example .env      # sonra .env faylına BİR açar yazın: ANTHROPIC_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY
```

`.env` faylı `.gitignore`-dadır və GitHub-a yüklənmir. Kodda heç bir açar yoxdur.

## Sistemin axını

```
Rəy mətni ─► Preprocess ─────────────► Model ──────────────────────► Ton + mövzu ─► Ümumi statistika
             • NFC, URL silmə           • Lüğət mühərriki (offline)      • sentiment
             • az lower (I→ı, İ→i)        ↓ etibarlılıq < 0.65             • topics + aspects
             • diakritik qatlama          ↓ və ya sarkazm şübhəsi          • confidence
             • dil təyini (az/en/ru)      ↓ və ya naməlum dil              • sarcasm
             • cümlə hissələrinə bölmə  • LLM (Claude / OpenAI / Gemini)
```

### JSON çıxışı

```json
{
  "text": "Çatdırılma çox gecikdi, amma məhsul keyfiyyətlidir.",
  "sentiment": "neutral",
  "topics": ["delivery", "quality"],
  "confidence": 0.68,
  "aspects": {"delivery": "negative", "quality": "positive"},
  "sarcasm": false,
  "language": "az",
  "engine": "rule"
}
```

Tapşırıqdakı formatla eynidir. Üstəlik `aspects` sahəsi hər mövzuya münasibəti ayrıca göstərir: rəy ümumilikdə neytraldır, çünki çatdırılma pis, keyfiyyət isə yaxşıdır. Biznes üçün əsas məlumat da elə budur.

## Model seçimi və səbəbi

Üç variantı müqayisə etdim:

| Variant | Üstünlük | Çatışmazlıq |
|---|---|---|
| **Hazır HF modeli** (məs. çoxdilli XLM-R sentiment) | Pulsuz, lokal | Azərbaycan dilində zəifdir; mövzu çıxarmır; "neytral = qarışıq" qaydamızı bilmir; GPU/yaddaş tələb edir |
| **scikit-learn klassifikatoru** (TF-IDF + LogReg) | Sürətli, sadə | Öyrətmək üçün yüzlərlə işarələnmiş Azərbaycan dilli rəy lazımdır, bizdə isə yoxdur |
| **LLM API** (Claude / GPT / Gemini) | Azərbaycan dilini, sarkazmı və konteksti anlayır | Pullu, yavaş (~1 s), internet və açar tələb edir |

**Seçim hibrid sistemdir: əvvəl lüğət mühərriki işləyir, yalnız qeyri-müəyyən hallar LLM-ə gedir.**

1. **Lüğət mühərriki** (`analyzer/rule_engine.py`) Azərbaycan dili üçün yazılıb:
   - **Söz kökü ilə uyğunlaşdırma.** Azərbaycan dili iltisaqi dildir: `gecik` kökü *gecikdi, gecikmə, gecikib* sözlərini tutur. Ən uzun kök qalib gəlir, ona görə `problemsiz` (+) `problem` (−) kökünü üstələyir.
   - **İnkar** üç formada tanınır: sözdən sonra gələn inkar (*yaxşı **deyil***, *tövsiyə **etmirəm***), şəkilçi ilə inkar (*bəyən**mə**dim*) və ingilis/rus dilində sözdən əvvəl gələn inkar (*not good*). *Pis deyil* "yaxşı" demək deyil, ona görə yalnız zəif müsbət sayılır.
   - **Gücləndirici və zəiflədicilər:** *çox, lap, olduqca* / *bir az, nisbətən*.
   - **Qarışıq rəy qaydası:** bir tərəf digərindən 2 dəfədən çox güclü deyilsə, ton `neutral` olur. Tapşırıqdakı nümunə də belədir.
   - **Müddət ipucu:** çatdırılma kontekstində *3 həftəyə gəldi* mənfi, *1 günə gəldi* müsbət sayılır.
   - **İzah olunma:** hər qərarın arxasındakı sözlər və çəkilər göstərilir (`explanation.evidence`).
   - Pulsuzdur, internet tələb etmir, rəy başına ~0.1 ms çəkir.
2. **LLM** (`analyzer/llm_engine.py`) üçün sərt JSON sxemi, tərif, few-shot nümunələr, `temperature=0` və nəticənin yoxlanması (yalnız icazəli etiketlər qəbul olunur, confidence 0–1 aralığına salınır) istifadə olunur. Prompt-injection-a qarşı rəy mətni "data" kimi işarələnir.
3. **Hibrid marşrutlaşdırma** (`analyzer/hybrid.py`): rəy LLM-ə yalnız bu hallarda göndərilir: etibarlılıq < 0.65, sarkazm şübhəsi, heç bir ipucu yoxdur, və ya dil `ru`/naməlumdur. LLM xəta verərsə, lüğət nəticəsi qaytarılır və `engine` sahəsində bu qeyd olunur. Tətbiq heç vaxt dayanmır.

Nəticədə xərc azalır: holdout dəstində rəylərin yalnız **50%-i** LLM-ə gedərdi (bax: aşağıda).

## Düşünmə hissəsi: sarkazm

> *"Əla, sifarişim cəmi 3 həftəyə gəldi"*

Sadə model burada *əla* sözünü görüb **müsbət** cavab verir. Bunu üç qatda idarə edirəm:

**1. Evristik aşkarlama (offline).** `_detect_sarcasm()` bu siqnalları axtarır:
- Rəy qısa tərif nidası ilə başlayır (*Əla, / Super, / Möhtəşəm xidmət!*), sonra konkret şikayət gəlir və aralarında *amma/lakin* yoxdur. Əgər *amma* varsa, bu adətən səmimi qarışıq rəydir: *"Xidmət əla idi, amma qiymət bahadır"*.
- *cəmi / yalnız* sözü + çox uzun gözləmə (*cəmi 3 həftə*)
- İronik ifadələr: *nə yaxşı ki* + şikayət, *yeah right*
- Göz fırladan emoji (🙄 🙃 😒) + tərif, dırnaq içində tərif (*"əla" xidmət*)

**2. Şübhə olduqda tərif sözləri ironik sayılır.** Onların çəkisi mənfiyə çevrilir və etibarlılıq ≤ 0.65 ilə məhdudlaşdırılır. Bu, sistemin "əmin deyiləm" deməsidir.

**3. Aşağı etibarlılıq rəyi LLM-ə ötürür.** Hibrid rejimdə sarkazm şübhəsi olan hər rəy LLM-ə gedir. Prompt ona tərif sözlərinə yox, **faktlara** (3 həftə gecikmə) əsasən qərar verməyi tapşırır.

**Səmimi tərifi səhvən sarkazm saymamaq** üçün də test var: *"Əla, sifarişim cəmi 1 günə gəldi"* → **positive**, `sarcasm: false`.

**Məhdudiyyətlər (dürüst qiymətləndirmə).** Tərif sözü olmayan ironiya evristikadan yayınır: *"Təbii ki, yenə də gecikdiniz, adət etmişik artıq"* (holdout H16). İngilis dilində tərif nidasından sonra vergül gəlməyən hal da tutulmur (H10). Bunlar ancaq LLM ilə həll olunur. Real istifadədə növbəti addım belə olardı: LLM-in sarkazm qərarlarını yığmaq və onlarla kiçik bir klassifikator öyrətmək.

## Nəticənin yoxlanılması

Əl ilə işarələnmiş iki test dəsti var. Hər rəydə ton, mövzular və sarkazm qeyd olunub:

- `tests/test_set.csv`: **32 rəy (dev)**. Bu dəsti əvvəl yazdım, sonra lüğəti qurarkən ondan istifadə etdim. Ona görə nəticəsi **optimistikdir**.
- `tests/holdout_set.csv`: **20 rəy (holdout)**. Lüğət hazır olduqdan sonra yazıldı, **bir dəfə** ölçüldü və tənzimləmədə istifadə olunmadı. **Real dəqiqliyi bu göstərir.**

Hər iki dəstə qarışıq rəylər, inkar, diakritiksiz yazı, ingilis/rus dili və 7 sarkastik rəy daxildir.

`python evaluate.py` əmrinin nəticəsi (lüğət mühərriki, offline). Tam hesabat: `results/eval_report_rule.md`.

| Göstərici | Dev (32) | **Holdout (20)** |
|---|---|---|
| Ton dəqiqliyi (accuracy) | 100% | **60%** |
| Ton macro-F1 | 1.00 | 0.59 |
| Mövzu micro-F1 | 1.00 | 0.86 |
| Sarkastik rəylərdə düzgün ton | 5/5 | 1/2 |
| LLM-ə gedəcək rəylər (hibrid) | 11/32 | 10/20 |
| Lüğətin səhvlərindən LLM-ə ötürülənlər | – | **6/8** |
| Lüğətin özündə saxladığı rəylərdə dəqiqlik | 100% | **80%** |
| Majority-class baseline | 44% | 50% |

**Ablation (hər komponentin töhfəsi, ton dəqiqliyi):**

| Konfiqurasiya | Dev | Holdout |
|---|---|---|
| Tam sistem | 100% | 60% |
| İnkar olmadan | 91% | 55% |
| Sarkazm evristikası olmadan | 88% | 60% |
| Qarışıq rəy qaydası olmadan | 91% | 60% |
| Yalnız lüğət (heç bir qayda yoxdur) | 81% | 55% |

**Nəticələrin şərhi:**
- Dev ilə holdout arasındakı fərq (100% → 60%) əl ilə yazılmış lüğətin əsas zəifliyidir: lüğətdə olmayan ifadələri tanımır. Məsələn, *yoldadır*, *işləməyi dayandırdı*, *qutusu açılmışdı* və *"Pulsuz yazmışdınız, amma 5 manat aldılar"* kimi gizli şikayətlər.
- Buna baxmayaraq, **lüğətin səhvlərinin 8-dən 6-sı aşağı etibarlılıqla gəlir və hibrid rejimdə avtomatik LLM-ə ötürülür.** Lüğətin özündə saxladığı rəylərdə dəqiqlik 80%-dir. Deməli, confidence score həqiqətən işləyir və marşrutlaşdırma üçün etibarlıdır. Hibrid dizaynın əsas əsaslandırması da budur.
- Lüğətin özündə saxlayıb səhv etdiyi 2 hal (H10 ingilis sarkazmı, H17 gizli şikayət) növbəti təkmilləşdirmə üçün açıq qalır.

**LLM və hibrid rejimin ölçülməsi** (API açarı lazımdır):

```bash
python evaluate.py --engine llm       # → results/eval_report_llm.md
python evaluate.py --engine hybrid    # → results/eval_report_hybrid.md
```

Hər qiymətləndirmə nəticəsi `results/` qovluğunda saxlanılır: markdown hesabat, JSON metrikalar və hər rəy üzrə proqnozlar (CSV). Bu nəticələri interfeysdəki "✅ Dəqiqlik testi" bölməsində də canlı yoxlamaq olar.

![Dəqiqlik testi](docs/screenshot_eval.png)

## Toplu analiz və statistika

![Toplu analiz](docs/screenshot_batch.png)

CSV faylında mətn sütunu avtomatik tapılır (`text`, `review`, `rəy`, `comment`... və ya ən uzun mətn sütunu). Ayırıcı (`,` `;` tab) və kodlaşma (UTF-8, Windows-1254/1251) da avtomatik təyin olunur.

## REST API

```bash
curl -X POST localhost:8000/analyze -H "Content-Type: application/json" \
     -d '{"text": "Əla, sifarişim cəmi 3 həftəyə gəldi.", "mode": "hybrid", "explain": true}'

curl -X POST localhost:8000/analyze/batch -H "Content-Type: application/json" \
     -d '{"texts": ["Məhsul əladır", "Kuryer gecikdi"], "mode": "rule"}'

curl -X POST "localhost:8000/analyze/csv?mode=rule" -F "file=@data/sample_reviews.csv"
```

`mode`: `hybrid` (default) · `rule` (offline) · `llm`

## Layihənin strukturu

```
smart-feedback-analyzer/
├── app.py                  # Streamlit interfeysi
├── api.py                  # FastAPI
├── evaluate.py             # dəqiqlik testi + ablation (scikit-learn metrikaları)
├── analyzer/
│   ├── preprocess.py       # təmizləmə, az lower-case, diakritik qatlama, dil, seqmentləşdirmə
│   ├── lexicon.py          # ton/mövzu lüğəti (az + en + ru)
│   ├── rule_engine.py      # offline mühərrik: inkar, gücləndirici, sarkazm, aspektlər
│   ├── llm_engine.py       # Claude / OpenAI / Gemini, JSON sxemi və yoxlanması
│   ├── hybrid.py           # FeedbackAnalyzer: marşrutlaşdırma, fallback, cache, paralel batch
│   └── stats.py            # statistika, CSV oxuma
├── data/sample_reviews.csv # 50 rəylik demo
├── tests/
│   ├── test_set.csv        # 32 işarələnmiş rəy (dev)
│   ├── holdout_set.csv     # 20 işarələnmiş rəy (holdout)
│   └── test_analyzer.py    # 20 unit test (pytest)
├── results/                # evaluate.py nəticələri
├── requirements.txt
└── .env.example            # açar şablonu (.env GitHub-a yüklənmir)
```

## Məhdudiyyətlər və növbəti addımlar

- **Lüğətin əhatəsi məhduddur** (holdout 60%). Real məlumatla növbəti addım belə olardı: hibrid rejimdə LLM-in verdiyi etiketləri yığmaq, onlarla TF-IDF + LogisticRegression (və ya kiçik bir BERT modeli) öyrətmək və LLM xərcini daha da azaltmaq. Bu, "LLM müəllim, kiçik model şagird" (distillation) yanaşmasıdır.
- Test dəstləri kiçikdir (52 rəy) və bir nəfər tərəfindən işarələnib. Nəticələrin etibarlılıq intervalı genişdir. Real layihədə 2 nəfərin işarələməsi və razılaşma ölçüsü (Cohen's κ) lazımdır.
- "Neytral" anlayışı subyektivdir. Mən tapşırıqdakı qaydaya əməl etdim: qarışıq rəy = neytral. `aspects` sahəsi isə məlumatın itməsinin qarşısını alır.
- Rus dili üçün lüğət minimaldır. Rusca rəylər hibrid rejimdə avtomatik LLM-ə gedir.
