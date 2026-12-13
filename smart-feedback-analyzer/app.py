"""Streamlit UI:  streamlit run app.py   ->  http://localhost:8501"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analyzer import FeedbackAnalyzer, compute_stats, parse_text_list, public_json, read_reviews_csv
from analyzer.lexicon import TOPIC_LABELS_AZ, TOPICS
from analyzer.llm_engine import available_provider

ROOT = Path(__file__).parent
SENT_AZ = {"positive": "Müsbət", "neutral": "Neytral", "negative": "Mənfi"}
SENT_COLOR = {"positive": "#16a34a", "neutral": "#94a3b8", "negative": "#dc2626"}
EXAMPLES = [
    "Çatdırılma çox gecikdi, amma məhsul keyfiyyətlidir.",
    "Əla, sifarişim cəmi 3 həftəyə gəldi.",
    "Satıcı çox mehriban idi, hər sualıma səbirlə cavab verdi.",
    "Qiymət çox bahadır, bu pula dəyməz.",
    "Catdirilma suretli idi, mehsul da ela.",
]

st.set_page_config(page_title="Smart Feedback Analyzer", page_icon="💬", layout="wide")
st.markdown("""
<style>
.chip{display:inline-block;padding:4px 12px;margin:2px 6px 2px 0;border-radius:999px;font-weight:600;font-size:.9rem}
.big{font-size:1.05rem}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def get_analyzer(mode: str, threshold: float) -> FeedbackAnalyzer:
    return FeedbackAnalyzer(mode=mode, threshold=threshold)


def chip(text: str, color: str) -> str:
    return f'<span class="chip" style="background:{color}22;color:{color};border:1px solid {color}55">{text}</span>'


def topic_az(t: str) -> str:
    return TOPIC_LABELS_AZ.get(t, t)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⚙️ Ayarlar")
    provider = available_provider()
    mode_labels = {"hybrid": "Hibrid (tövsiyə)", "rule": "Lüğət (offline)", "llm": "Yalnız LLM"}
    mode = st.radio("Model rejimi", list(mode_labels), format_func=mode_labels.get,
                    index=0 if provider else 1)
    threshold = st.slider("LLM-ə ötürmə həddi (etibarlılıq)", 0.5, 0.9, 0.65, 0.05,
                          help="Hibrid rejimdə lüğət mühərrikinin etibarlılığı bu həddən aşağıdırsa, "
                               "rəy LLM-ə göndərilir. Sarkazm şübhəsi də LLM-ə ötürülür.")
    if provider:
        st.success(f"LLM qoşulub: **{provider}**")
    else:
        st.warning("API açarı yoxdur — hər şey offline lüğət mühərriki ilə işləyir. "
                   "LLM üçün `.env` faylına açar əlavə edin.")
    show_expl = st.checkbox("İzahı göstər (hansı sözlər təsir etdi)", value=True)

analyzer = get_analyzer(mode, threshold)

st.title("💬 Smart Feedback Analyzer")
st.caption("Müştəri rəylərinin tonunu (Positive / Neutral / Negative) və mövzusunu "
           "(qiymət, xidmət, keyfiyyət, çatdırılma) müəyyən edən AI aləti · Azərbaycan, ingilis, rus dili")

tab1, tab2, tab3, tab4 = st.tabs(["🔍 Tək rəy", "📊 Toplu analiz", "✅ Dəqiqlik testi", "ℹ️ Necə işləyir"])

# ------------------------------------------------------------------ single review
with tab1:
    ex = st.selectbox("Nümunə seçin (və ya özünüz yazın)", ["—"] + EXAMPLES)
    text = st.text_area("Rəy mətni", value=EXAMPLES[0] if ex == "—" else ex, height=100)
    if st.button("Analyze", type="primary") and text.strip():
        r = analyzer.analyze(text)
        c1, c2, c3 = st.columns([1.2, 2, 1])
        c1.markdown("**Ton**<br>" + chip(r["sentiment"].upper(), SENT_COLOR[r["sentiment"]]),
                    unsafe_allow_html=True)
        topics_html = "".join(chip(topic_az(t), SENT_COLOR[r["aspects"].get(t, "neutral")]) for t in r["topics"]) \
            or chip("Mövzu tapılmadı", "#64748b")
        c2.markdown("**Mövzu** <small>(rəng = həmin mövzuya münasibət)</small><br>" + topics_html,
                    unsafe_allow_html=True)
        c3.metric("Etibarlılıq", f"{r['confidence']:.2f}")
        st.progress(r["confidence"])
        if r["sarcasm"]:
            st.warning("⚠️ Sarkazm şübhəsi: tərif sözləri pis faktla birlikdə işlənib, ton mənfi kimi qiymətləndirildi.")
        meta = f"Mühərrik: `{r['engine']}` · Dil: `{r['language']}`"
        if r.get("escalation_reason"):
            meta += f" · LLM-ə ötürülmə səbəbi: *{r['escalation_reason']}*"
        st.caption(meta)
        if show_expl:
            expl = r.get("explanation") or {}
            if expl.get("evidence"):
                st.markdown("**İzah:** təsir edən ifadələr")
                st.dataframe(pd.DataFrame(expl["evidence"]), hide_index=True, width="stretch")
            if expl.get("rationale"):
                st.info(f"LLM izahı: {expl['rationale']}")
        with st.expander("JSON nəticə", expanded=True):
            st.json(public_json(r))

# ------------------------------------------------------------------ batch
with tab2:
    src = st.radio("Mənbə", ["Demo dataset (50 rəy)", "CSV yüklə", "Siyahı yapışdır"], horizontal=True)
    texts: list[str] = []
    if src.startswith("Demo"):
        texts, _ = read_reviews_csv((ROOT / "data" / "sample_reviews.csv").read_bytes())
    elif src.startswith("CSV"):
        f = st.file_uploader("CSV faylı (sütun adı: text / review / rəy ... — avtomatik tapılır)", type=["csv", "txt"])
        if f:
            try:
                texts, col = read_reviews_csv(f.getvalue())
                st.caption(f"Mətn sütunu: **{col}** · {len(texts)} rəy")
            except ValueError as e:
                st.error(str(e))
    else:
        raw = st.text_area("Hər sətirdə bir rəy", height=160,
                           placeholder="Məhsul əladır\nÇatdırılma gecikdi\nQiymət bahadır")
        texts = parse_text_list(raw)

    if st.button(f"Analiz et ({len(texts)} rəy)", type="primary", disabled=not texts):
        bar = st.progress(0.0, text="Analiz edilir…")
        results = analyzer.analyze_batch(texts, progress=lambda d, n: bar.progress(d / n, text=f"{d}/{n}"))
        bar.empty()
        st.session_state["batch"] = results

    results = st.session_state.get("batch")
    if results:
        s = compute_stats(results)
        m = st.columns(5)
        m[0].metric("Analiz edilən rəy", s["total"])
        m[1].metric("Müsbət", f"{s['sentiment_pct']['positive']}%")
        m[2].metric("Neytral", f"{s['sentiment_pct']['neutral']}%")
        m[3].metric("Mənfi", f"{s['sentiment_pct']['negative']}%")
        m[4].metric("Ən çox qeyd olunan", topic_az(s["top_topic"]) if s["top_topic"] else "—",
                    f"{s['top_topic_count']} rəy", delta_color="off")
        st.caption(f"Orta etibarlılıq: {s['avg_confidence']} · Aşağı etibarlı (<0.65): {s['low_confidence']} · "
                   f"Sarkazm şübhəsi: {s['sarcasm_count']} · Mühərriklər: {s['engines']}")

        g1, g2 = st.columns(2)
        pie = go.Figure(go.Pie(labels=[SENT_AZ[k] for k in s["sentiment_counts"]],
                               values=list(s["sentiment_counts"].values()), hole=0.55,
                               marker_colors=[SENT_COLOR[k] for k in s["sentiment_counts"]], sort=False))
        pie.update_layout(title="Ton paylanması", height=340, margin=dict(t=50, b=10, l=10, r=10))
        g1.plotly_chart(pie, width="stretch")

        rows = [{"Mövzu": topic_az(t), "Ton": SENT_AZ[sent], "Say": c}
                for t in TOPICS for sent, c in s["topic_sentiment"][t].items()]
        bar_fig = px.bar(pd.DataFrame(rows), x="Mövzu", y="Say", color="Ton", barmode="stack",
                         color_discrete_map={SENT_AZ[k]: v for k, v in SENT_COLOR.items()},
                         title="Mövzular və hər mövzuya münasibət")
        bar_fig.update_layout(height=340, margin=dict(t=50, b=10, l=10, r=10))
        g2.plotly_chart(bar_fig, width="stretch")

        df = pd.DataFrame([{
            "Rəy": r["text"], "Ton": r["sentiment"], "Mövzular": ", ".join(topic_az(t) for t in r["topics"]),
            "Etibarlılıq": r["confidence"], "Sarkazm": "⚠️" if r["sarcasm"] else "", "Mühərrik": r["engine"],
        } for r in results])
        flt = st.multiselect("Tona görə filtr", list(SENT_AZ), default=list(SENT_AZ), format_func=SENT_AZ.get)
        st.dataframe(df[df["Ton"].isin(flt)], hide_index=True, width="stretch",
                     column_config={"Etibarlılıq": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})

        payload = {"stats": s, "results": [public_json(r) for r in results]}
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ JSON yüklə", json.dumps(payload, ensure_ascii=False, indent=2),
                           "feedback_analysis.json", "application/json")
        d2.download_button("⬇️ CSV yüklə", df.to_csv(index=False).encode("utf-8-sig"),
                           "feedback_analysis.csv", "text/csv")

# ------------------------------------------------------------------ evaluation
with tab3:
    st.markdown("İşarələnmiş test dəstləri üzərində modelin dəqiqliyi. **Dev** dəsti lüğət qurularkən "
                "istifadə olunub; **holdout** dəsti sonra yazılıb və tənzimləmədə istifadə olunmayıb — "
                "real dəqiqliyi holdout göstərir.")
    which = st.radio("Test dəsti", ["holdout", "dev"], horizontal=True)
    if st.button("Testi işə sal"):
        from evaluate import SETS, evaluate, load
        metrics, preds = evaluate(load(SETS[which]), analyzer)
        k = st.columns(4)
        k[0].metric("Ton dəqiqliyi", f"{metrics['sentiment_accuracy']:.0%}")
        k[1].metric("Ton macro-F1", f"{metrics['sentiment_macro_f1']:.2f}")
        k[2].metric("Mövzu micro-F1", f"{metrics['topic_micro_f1']:.2f}")
        k[3].metric("Sarkastik rəylər düzgün", f"{metrics['sarcastic_correct_sentiment']}/{metrics['sarcastic_reviews']}")
        labels = ["positive", "neutral", "negative"]
        cm = px.imshow(metrics["confusion_matrix"], x=labels, y=labels, text_auto=True,
                       color_continuous_scale="Blues", labels=dict(x="Proqnoz", y="Həqiqi"),
                       title="Confusion matrix")
        cm.update_layout(height=360)
        c1, c2 = st.columns([1, 1.4])
        c1.plotly_chart(cm, width="stretch")
        c2.dataframe(preds[["text", "sentiment", "pred_sentiment", "topics", "pred_topics", "confidence",
                            "sentiment_ok"]], hide_index=True, width="stretch", height=360)

# ------------------------------------------------------------------ about
with tab4:
    st.markdown("""
**Axın:** Rəy mətni → Təmizləmə + dil → Model → Ton + mövzu → Ümumi statistika

**Hibrid model**
1. **Lüğət mühərriki (offline)** — Azərbaycan dili üçün əl ilə yazılmış lüğət: söz kökləri (*gecik* → gecikdi, gecikmə),
   inkar (*yaxşı deyil*, *bəyənmədim*), gücləndiricilər (*çox*), qarışıq rəylər, müddət ipucları (*3 həftəyə gəldi*),
   sarkazm evristikası. Pulsuzdur, ~0.1 ms, hər qərar izah olunur.
2. **LLM (Claude / OpenAI / Gemini)** — yalnız qeyri-müəyyən rəylər (aşağı etibarlılıq, sarkazm şübhəsi, naməlum dil) göndərilir.
3. LLM əlçatmazdırsa, sistem lüğət nəticəsini qaytarır — tətbiq heç vaxt dayanmır.

Ətraflı: `README.md`.
""")
