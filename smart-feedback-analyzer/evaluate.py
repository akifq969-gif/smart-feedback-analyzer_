"""Evaluate the analyzer on labelled test sets and write results/ (report + predictions).

    python evaluate.py                 # rule engine + ablation study (offline, free)
    python evaluate.py --engine llm    # needs an API key in .env
    python evaluate.py --engine hybrid

Two labelled sets:
  tests/test_set.csv     32 reviews - DEV set: written first, then used while building the lexicon
  tests/holdout_set.csv  20 reviews - HOLDOUT: written later and never used for tuning
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import MultiLabelBinarizer

from analyzer import FeedbackAnalyzer, RuleConfig
from analyzer.lexicon import TOPICS

ROOT = Path(__file__).parent
SETS = {"dev": ROOT / "tests" / "test_set.csv", "holdout": ROOT / "tests" / "holdout_set.csv"}
LABELS = ["positive", "neutral", "negative"]

ABLATIONS = {
    "full": RuleConfig(),
    "no_negation": replace(RuleConfig(), use_negation=False),
    "no_sarcasm": replace(RuleConfig(), use_sarcasm=False),
    "no_mixed_rule": replace(RuleConfig(), use_mixed_rule=False),
    "lexicon_only": RuleConfig(use_negation=False, use_modifiers=False, use_duration_cue=False,
                               use_sarcasm=False, use_mixed_rule=False),
}


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False)
    df["topic_list"] = df["topics"].apply(lambda s: [t for t in str(s).split(";") if t])
    df["sarcasm"] = df["sarcasm"].astype(int).astype(bool)
    return df


def evaluate(df: pd.DataFrame, analyzer: FeedbackAnalyzer) -> tuple[dict, pd.DataFrame]:
    t0 = time.perf_counter()
    preds = [analyzer.analyze(t) for t in df["text"]]
    elapsed = time.perf_counter() - t0
    y_true, y_pred = df["sentiment"].tolist(), [p["sentiment"] for p in preds]
    mlb = MultiLabelBinarizer(classes=list(TOPICS))
    T = mlb.fit_transform(df["topic_list"])
    P = mlb.transform([p["topics"] for p in preds])
    sarc = df["sarcasm"].tolist()
    sarc_idx = [i for i, s in enumerate(sarc) if s]
    metrics = {
        "n": len(df),
        "sentiment_accuracy": round(accuracy_score(y_true, y_pred), 3),
        "sentiment_macro_f1": round(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0), 3),
        "topic_micro_f1": round(f1_score(T, P, average="micro", zero_division=0), 3),
        "topic_exact_match": round(sum((T[i] == P[i]).all() for i in range(len(df))) / len(df), 3),
        "sarcastic_reviews": len(sarc_idx),
        "sarcastic_correct_sentiment": sum(y_true[i] == y_pred[i] for i in sarc_idx),
        "sarcasm_flag_recall": round(sum(preds[i]["sarcasm"] for i in sarc_idx) / max(1, len(sarc_idx)), 3),
        "sarcasm_false_flags": sum(p["sarcasm"] and not s for p, s in zip(preds, sarc)),
        "avg_confidence": round(sum(p["confidence"] for p in preds) / len(preds), 3),
        "ms_per_review": round(1000 * elapsed / len(df), 2),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "per_class": classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0),
        # hybrid routing simulated on the rule output: which reviews WOULD go to the LLM?
        "would_escalate": sum(bool(analyzer.needs_llm(p)) for p in preds if p["engine"].startswith("rule")),
        "rule_errors": sum(a != b for a, b in zip(y_true, y_pred)),
        "rule_errors_escalated": sum(a != b and bool(analyzer.needs_llm(p))
                                     for a, b, p in zip(y_true, y_pred, preds) if p["engine"].startswith("rule")),
        "rule_accuracy_on_kept": round(
            sum(a == b for a, b, p in zip(y_true, y_pred, preds) if not analyzer.needs_llm(p))
            / max(1, sum(not analyzer.needs_llm(p) for p in preds)), 3),
        "engines_used": pd.Series([p["engine"].split(" (")[0] for p in preds]).value_counts().to_dict(),
    }
    out = df[["id", "text", "sentiment", "topics", "sarcasm"]].copy()
    out["pred_sentiment"] = y_pred
    out["pred_topics"] = [";".join(p["topics"]) for p in preds]
    out["pred_sarcasm"] = [p["sarcasm"] for p in preds]
    out["confidence"] = [p["confidence"] for p in preds]
    out["engine"] = [p["engine"] for p in preds]
    out["sentiment_ok"] = out["sentiment"] == out["pred_sentiment"]
    out["topics_ok"] = [set(a) == set(b.split(";") if b else []) for a, b in zip(df["topic_list"], out["pred_topics"])]
    return metrics, out


def cm_markdown(cm: list[list[int]]) -> str:
    rows = ["| gold \\ pred | positive | neutral | negative |", "|---|---|---|---|"]
    rows += [f"| **{LABELS[i]}** | " + " | ".join(map(str, r)) + " |" for i, r in enumerate(cm)]
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["rule", "hybrid", "llm"], default="rule")
    ap.add_argument("--no-ablation", action="store_true")
    args = ap.parse_args()
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)

    analyzer = FeedbackAnalyzer(mode=args.engine)
    if args.engine != "rule" and not analyzer.llm_available:
        raise SystemExit(f"LLM not available: {analyzer.llm_error}")

    report = [f"# Evaluation report — engine: `{args.engine}`\n",
              "Generated by `python evaluate.py" + (f" --engine {args.engine}" if args.engine != "rule" else "") + "`.\n"]
    all_metrics: dict = {}
    for name, path in SETS.items():
        df = load(path)
        m, preds = evaluate(df, analyzer)
        all_metrics[name] = m
        preds.to_csv(out_dir / f"predictions_{args.engine}_{name}.csv", index=False)
        report += [
            f"\n## {name} set ({m['n']} reviews)\n",
            "| metric | value |", "|---|---|",
            f"| Sentiment accuracy | **{m['sentiment_accuracy']:.0%}** |",
            f"| Sentiment macro-F1 | {m['sentiment_macro_f1']:.2f} |",
            f"| Topic micro-F1 | {m['topic_micro_f1']:.2f} |",
            f"| Topic exact match | {m['topic_exact_match']:.0%} |",
            f"| Sarcastic reviews: correct sentiment | {m['sarcastic_correct_sentiment']}/{m['sarcastic_reviews']} |",
            f"| Sarcasm flag recall / false flags | {m['sarcasm_flag_recall']:.0%} / {m['sarcasm_false_flags']} |",
            f"| Avg confidence | {m['avg_confidence']} |",
            f"| Speed | {m['ms_per_review']} ms/review |",
            f"| Engines used | {m['engines_used']} |",
            *([f"| Hybrid routing: reviews that would go to the LLM | {m['would_escalate']}/{m['n']} |",
               f"| Hybrid routing: rule errors that would go to the LLM | {m['rule_errors_escalated']}/{m['rule_errors']} |",
               f"| Rule accuracy on reviews it keeps (not sent to LLM) | {m['rule_accuracy_on_kept']:.0%} |"]
              if args.engine == "rule" else []),
            "\nConfusion matrix:\n", cm_markdown(m["confusion_matrix"]),
        ]
        errors = preds[~(preds["sentiment_ok"] & preds["topics_ok"])]
        if len(errors):
            report += ["\nErrors:\n", "| id | text | gold | predicted |", "|---|---|---|---|"]
            for _, r in errors.iterrows():
                report.append(f"| {r['id']} | {r['text']} | {r['sentiment']} [{r['topics']}] | "
                              f"{r['pred_sentiment']} [{r['pred_topics']}] (conf {r['confidence']}) |")

    if args.engine == "rule" and not args.no_ablation:
        report += ["\n## Ablation study (rule engine, sentiment accuracy)\n",
                   "| configuration | dev | holdout |", "|---|---|---|"]
        all_metrics["ablation"] = {}
        for name, cfg in ABLATIONS.items():
            a = FeedbackAnalyzer(mode="rule", rule_config=cfg)
            accs = [evaluate(load(p), a)[0]["sentiment_accuracy"] for p in SETS.values()]
            all_metrics["ablation"][name] = dict(zip(SETS, accs))
            report.append(f"| {name} | {accs[0]:.0%} | {accs[1]:.0%} |")
        majority = {k: round((load(p)["sentiment"] == load(p)["sentiment"].mode()[0]).mean(), 3)
                    for k, p in SETS.items()}
        all_metrics["ablation"]["majority_baseline"] = majority
        report.append(f"| majority-class baseline | {majority['dev']:.0%} | {majority['holdout']:.0%} |")

    (out_dir / f"eval_report_{args.engine}.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    (out_dir / f"eval_metrics_{args.engine}.json").write_text(json.dumps(all_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
