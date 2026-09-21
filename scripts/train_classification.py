"""
Phase I -- Concept 3: Text Classification (domain routing).

Trains and evaluates the two classifiers described in src/classification.py:
  1. EnglishPivotClassifier   -- trained/evaluated on English rows only.
  2. MultilingualNativeClassifier -- trained/evaluated on ALL languages
     (native scripts + romanised + noisy) directly, no translation.

Both are evaluated on dev/test with accuracy, macro P/R/F1 and per-domain
breakdown, plus the multilingual model's accuracy is additionally broken
down per language so we can see whether any single language drags down
the average.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from config import PROC_DIR, MODEL_DIR, METRIC_DIR, FIG_DIR, TAB_DIR, DOMAINS  # noqa: E402
from src.classification import EnglishPivotClassifier, MultilingualNativeClassifier  # noqa: E402
from src.evaluation.classification_eval import evaluate_predictions, plot_confusion, save_metrics  # noqa: E402


def main():
    train = pd.read_csv(PROC_DIR / "train.csv")
    dev = pd.read_csv(PROC_DIR / "dev.csv")
    test = pd.read_csv(PROC_DIR / "test.csv")

    report = {}

    # ---------------------------------------------------------------
    # 1) English-pivot classifier (trained on English rows only)
    # ---------------------------------------------------------------
    en_train = train[train.lang == "en"]
    print(f"English-pivot classifier: {len(en_train)} training rows")

    en_clf = EnglishPivotClassifier(C=1.0).fit(en_train.text, en_train.domain)
    en_clf.save(MODEL_DIR / "classifier_english_pivot.joblib")

    for split_name, df in [("dev", dev), ("test", test)]:
        en_part = df[df.lang == "en"].copy()
        en_part["pred"] = en_clf.predict(en_part.text)
        m = evaluate_predictions(en_part.domain, en_part.pred, DOMAINS)
        report[f"english_pivot_{split_name}"] = m
        plot_confusion(en_part.domain, en_part.pred, DOMAINS,
                        f"Domain classification (English-pivot, {split_name})",
                        FIG_DIR / f"classification_confusion_en_{split_name}.png")

    # ---------------------------------------------------------------
    # 2) Multilingual native classifier (trained on ALL languages)
    # ---------------------------------------------------------------
    print(f"Multilingual-native classifier: {len(train)} training rows, "
          f"{train.lang.nunique()} language variants")

    ml_clf = MultilingualNativeClassifier(C=1.0, ngram_range=(1, 3)).fit(train.text, train.domain)
    ml_clf.save(MODEL_DIR / "classifier_multilingual_native.joblib")

    per_lang_rows = []
    for split_name, df in [("dev", dev), ("test", test)]:
        part = df.copy()
        part["pred"] = ml_clf.predict(part.text)
        m = evaluate_predictions(part.domain, part.pred, DOMAINS)
        report[f"multilingual_native_{split_name}"] = m
        plot_confusion(part.domain, part.pred, DOMAINS,
                        f"Domain classification (multilingual native, {split_name})",
                        FIG_DIR / f"classification_confusion_ml_{split_name}.png")

        for lang, sub in part.groupby("lang"):
            acc = (sub.pred == sub.domain).mean()
            per_lang_rows.append({"split": split_name, "lang": lang,
                                   "n": len(sub), "accuracy": round(acc, 4)})

    per_lang_df = pd.DataFrame(per_lang_rows)
    per_lang_df.to_csv(TAB_DIR / "classification_per_language_accuracy.csv", index=False)

    save_metrics(report, METRIC_DIR / "classification_metrics.json")

    summary_rows = []
    for key, m in report.items():
        summary_rows.append({
            "model_split": key,
            "accuracy": round(m["accuracy"], 4),
            "macro_precision": round(m["macro_precision"], 4),
            "macro_recall": round(m["macro_recall"], 4),
            "macro_f1": round(m["macro_f1"], 4),
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(TAB_DIR / "classification_summary.csv", index=False)

    print("\n=== Classification summary ===")
    print(summary.to_string(index=False))
    print("\n=== Multilingual-native accuracy per language ===")
    print(per_lang_df.to_string(index=False))
    print(f"\nsaved metrics -> {METRIC_DIR / 'classification_metrics.json'}")
    print(f"saved summary -> {TAB_DIR / 'classification_summary.csv'}")
    print(f"saved models  -> {MODEL_DIR}")


if __name__ == "__main__":
    main()
